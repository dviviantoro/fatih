mod config;
mod doc;
mod error;
mod routes;
mod state;
mod tls;
mod ws;

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;
use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

use crate::config::Settings;
use crate::doc::ApiDoc;
use crate::state::AppState;

/// Spawns the hands-free orchestrator loop as a background task sharing this
/// process's already-loaded models/db — per `ui_architecture.md` §2.3, the
/// browser `/voice` page and the physical mic/speaker loop are two clients
/// of the *same* backend, not separate deployments. If no mic/speaker is
/// attached (e.g. this dev machine), `orchestrator::run` fails fast on
/// startup and we just log a warning — the rest of the server (text chat,
/// browser voice) keeps working normally.
#[allow(clippy::too_many_arguments)]
/// Bridges the orchestrator's per-session `mpsc` outputs onto process-wide
/// `broadcast` channels, so any number of `/handsfree` browser tabs can watch
/// the single physical loop without competing for one receiver.
fn forward_to_broadcast(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    tx: tokio::sync::broadcast::Sender<String>,
) {
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            // Errors here just mean nobody is watching right now.
            let _ = tx.send(msg);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn spawn_orchestrator(
    wakeword_paths: orchestrator::WakewordPaths,
    db: db::Db,
    llm: Arc<llm::LlmEngine>,
    asr: Arc<asr::AsrEngine>,
    tts: Arc<tts::SharedTtsEngine>,
    voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
    embedder: Arc<rag::SharedEmbeddingEngine>,
    rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    status_tx: tokio::sync::broadcast::Sender<orchestrator::State>,
    transcript_bcast: tokio::sync::broadcast::Sender<String>,
    response_bcast: tokio::sync::broadcast::Sender<String>,
    devices: audio::DeviceSelection,
    playback: Arc<audio::PlaybackQueue>,
    handsfree: Arc<state::HandsFreeStatus>,
) -> tokio::task::JoinHandle<()> {
    let (transcript_tx, transcript_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let (response_tx, response_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    forward_to_broadcast(transcript_rx, transcript_bcast);
    forward_to_broadcast(response_rx, response_bcast);

    let deps = orchestrator::OrchestratorDeps {
        db,
        llm,
        asr,
        tts,
        voice_styles,
        embedder,
        rag_index,
        wakeword_paths,
        wake_debounce_frames: 2,
        trailing_silence_ms: 600,
        min_speech_ms: 200,
        status_tx: Some(status_tx),
        transcript_tx: Some(transcript_tx),
        response_tx: Some(response_tx),
    };

    tokio::spawn(async move {
        tracing::info!("starting hands-free orchestrator loop");
        match orchestrator::run(deps, devices, playback).await {
            Ok(()) => handsfree.set_stopped("hands-free loop exited".to_string()),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "hands-free orchestrator loop stopped (expected if no mic/speaker is attached)"
                );
                handsfree.set_stopped(e.to_string());
            }
        }
    })
}

/// Resolves once a shutdown signal (Ctrl+C or SIGTERM) is received.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received, draining connections");
}

/// Scans `<tts_model_dir>/voice_styles/*.json`, loading each into memory and
/// building the `db::Voice` rows to seed at startup (database_schema.md's
/// "populated at startup by scanning the Supertonic voice assets directory").
fn discover_voices(
    tts_model_dir: &str,
) -> (Vec<db::Voice>, HashMap<String, Arc<tts::Style>>) {
    let dir = Path::new(tts_model_dir).join("voice_styles");
    let mut db_voices = Vec::new();
    let mut styles = HashMap::new();

    let Ok(entries) = std::fs::read_dir(&dir) else {
        tracing::warn!(dir = %dir.display(), "voice_styles directory not found; no voices loaded");
        return (db_voices, styles);
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };

        match tts::load_voice_style(&path) {
            Ok(style) => {
                let display_name = match id.chars().next() {
                    Some('M') => format!("Male {}", &id[1..]),
                    Some('F') => format!("Female {}", &id[1..]),
                    _ => id.to_string(),
                };
                db_voices.push(db::Voice {
                    id: id.to_string(),
                    display_name,
                    language: "multilingual".to_string(),
                });
                styles.insert(id.to_string(), Arc::new(style));
            }
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "failed to load voice style");
            }
        }
    }

    db_voices.sort_by(|a, b| a.id.cmp(&b.id));
    (db_voices, styles)
}

/// Installs the log filter and routes llama.cpp/ggml's own logging through
/// `tracing` so it obeys that filter.
///
/// Without the `send_logs_to_tracing` call, llama.cpp writes straight to
/// stderr with its built-in callback, which is where the endless
/// `CUDA Graph id N reused` / `graph_reserve:` / `llama_model_loader:` wall
/// of text came from — it bypassed `tracing` entirely, so no filter could
/// touch it. Those are `GGML_LOG_DEBUG`/`INFO` records, so once they're
/// inside `tracing` the default `warn` directive below drops them while
/// still surfacing genuine llama.cpp warnings and errors.
fn init_logging() {
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::EnvFilter;

    // `RUST_LOG` still wins when set, so verbose debugging stays one env var
    // away (e.g. `RUST_LOG=debug`, or `RUST_LOG=info,llama-cpp-2=debug`).
    let filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .with_env_var("RUST_LOG")
        .from_env_lossy()
        // Noisy dependencies: only complain when something is actually wrong.
        .add_directive("llama-cpp-2=warn".parse().expect("static directive"))
        .add_directive("ort=warn".parse().expect("static directive"))
        .add_directive("hyper=warn".parse().expect("static directive"))
        .add_directive("hyper_util=warn".parse().expect("static directive"))
        .add_directive("reqwest=warn".parse().expect("static directive"))
        .add_directive("tower_http=warn".parse().expect("static directive"));

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();

    llm::route_llama_logs_to_tracing();
}

#[tokio::main]
async fn main() {
    init_logging();

    // No CLI framework — one boolean flag doesn't need one. `--headless`
    // (or `-H`) skips the web server and browser UI entirely: just the
    // physical hands-free loop, for running unattended on the robot itself
    // (see `start.sh`, which is the friendlier way to invoke this).
    let headless = std::env::args().any(|a| a == "--headless" || a == "-H");
    // Web server stays on (so a phone can reach `/ptt`), but the physical
    // USB mic/speaker hands-free loop is skipped — otherwise it would sit
    // there also listening for "fatih" on the robot's own mic at the same
    // time as the phone, competing for the same conversation.
    let phone_mic_only = std::env::args().any(|a| a == "--phone-mic" || a == "-P");
    if headless && phone_mic_only {
        tracing::error!(
            "--headless and --phone-mic are mutually exclusive: phone-mic mode needs the web \
             server to serve the /ptt page, but --headless disables the web server entirely."
        );
        std::process::exit(1);
    }
    tracing::info!(headless, phone_mic_only, "starting fatih-server");

    let settings =
        Settings::load("config.toml", "config.example.toml").expect("failed to load config.toml");

    let db = db::Db::open(&settings.database.path).expect("failed to open database");

    // Claim the port *before* loading ~3 GB of models. A second instance
    // otherwise spends a minute loading, then dies deep inside CUDA with
    // "unable to allocate CUDA0 buffer" — which reads like a broken GPU or a
    // too-small model rather than "the old one is still running". Failing
    // here instead makes the actual cause obvious and costs nothing.
    let addr = format!("{}:{}", settings.server.host, settings.server.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            tracing::error!(
                "port {addr} is already in use — another fatih-server is probably still \
                 running. Stop it first (pkill -f fatih-server), or change [server] port \
                 in config.toml."
            );
            std::process::exit(1);
        }
        Err(e) => {
            tracing::error!(error = %e, "failed to bind {addr}");
            std::process::exit(1);
        }
    };

    // Model paths are deliberately NOT hot-reloadable (CLAUDE.md) — a
    // `/config` selection only takes effect on the next restart, which is
    // why this is read once, here, rather than threaded through as live
    // config. Empty override = keep config.toml's default.
    let startup_config = db.get_config().await.expect("failed to read app_config");
    let llm_gguf_path = if startup_config.llm_model_path.trim().is_empty() {
        settings.models.llm_gguf_path.clone()
    } else {
        tracing::info!(
            path = %startup_config.llm_model_path,
            "using LLM model selected via /config (overrides config.toml)"
        );
        startup_config.llm_model_path.clone()
    };
    let embedding_model_path = if startup_config.embedding_model_path.trim().is_empty() {
        settings.models.embedding_model_path.clone()
    } else {
        tracing::info!(
            path = %startup_config.embedding_model_path,
            "using embedding model selected via /config (overrides config.toml)"
        );
        startup_config.embedding_model_path.clone()
    };

    tracing::info!(
        path = %llm_gguf_path,
        "loading LLM model (this can take a while on first load)"
    );
    let llm_engine = match llm::LlmEngine::load(
        Path::new(&llm_gguf_path),
        999,
        NonZeroU32::new(4096).expect("4096 is nonzero"),
    ) {
        Ok(engine) => engine,
        Err(e) => {
            // The GPU shares system RAM on Jetson, so "out of memory" here
            // usually means another process is holding it, not that the
            // model is too big for the board.
            tracing::error!(
                error = %e,
                "failed to load the LLM model. On this board the GPU shares system RAM, so \
                 this is most often caused by another process still holding memory — check \
                 with: ps -eo pid,rss,cmd --sort=-rss | head"
            );
            std::process::exit(1);
        }
    };
    let llm_engine = Arc::new(llm_engine);
    tracing::info!("LLM model loaded");

    tracing::info!(
        path = %settings.models.whisper_model_path,
        "starting whisper-server for ASR"
    );
    let asr_engine = asr::AsrEngine::load(
        Path::new(&settings.models.whisper_server_bin),
        Path::new(&settings.models.whisper_model_path),
        settings.models.whisper_server_port,
        true,
    )
    .await
    .expect("failed to start whisper-server");
    let asr_engine = Arc::new(asr_engine);
    tracing::info!("ASR (whisper-server) ready");

    tracing::info!(dir = %settings.models.tts_model_dir, "loading TTS model");
    let tts_onnx_dir = Path::new(&settings.models.tts_model_dir).join("onnx");
    let tts_engine = tts::TtsEngine::load(&tts_onnx_dir).expect("failed to load TTS model");
    let tts_engine = Arc::new(tts::SharedTtsEngine::new(tts_engine));
    tracing::info!("TTS model loaded");

    let (voices, voice_styles) = discover_voices(&settings.models.tts_model_dir);
    tracing::info!(count = voices.len(), "discovered voice styles");
    db.seed_voices(voices).await.expect("failed to seed voices");
    let voice_styles = Arc::new(voice_styles);

    tracing::info!("loading RAG embedding model");
    let embedding_engine = rag::EmbeddingEngine::load(
        Path::new(&embedding_model_path),
        Path::new(&settings.models.embedding_tokenizer_path),
    )
    .expect("failed to load embedding model");
    let embedder = Arc::new(rag::SharedEmbeddingEngine::new(embedding_engine));
    tracing::info!("RAG embedding model loaded");

    let initial_index = rag::load_index(&db)
        .await
        .expect("failed to load RAG index from database");
    tracing::info!(
        documents = initial_index.document_count(),
        chunks = initial_index.chunk_count(),
        "RAG index loaded"
    );
    let rag_index = Arc::new(tokio::sync::RwLock::new(initial_index));

    let wakeword_dir = Path::new(&settings.models.wakeword_model_dir);
    let wakeword_paths = orchestrator::WakewordPaths {
        melspectrogram: wakeword_dir.join("melspectrogram.onnx"),
        embedding: wakeword_dir.join("embedding_model.onnx"),
        classifier: wakeword_dir.join(&settings.models.wakeword_classifier_filename),
    };

    let (orchestrator_status, _) = tokio::sync::broadcast::channel(16);
    let (handsfree_transcript, _) = tokio::sync::broadcast::channel::<String>(64);
    let (handsfree_response, _) = tokio::sync::broadcast::channel::<String>(256);
    let audio_devices = settings.audio.selection();
    let handsfree = Arc::new(state::HandsFreeStatus::new(
        settings.audio.input_device.clone(),
        settings.audio.output_device.clone(),
    ));

    // Opened once, here, and shared (not opened separately by `orchestrator::run`
    // or per `/ptt` session) — there is exactly one physical speaker, so exactly
    // one `PlaybackQueue`/`cpal` output stream may own it. This is what makes
    // "/ptt phone mic, physical speaker" possible: the phone supplies the mic
    // audio, but the reply is enqueued onto this same queue the physical
    // hands-free loop would otherwise use, so it comes out of the robot's own
    // speaker either way. `None` (e.g. no speaker attached, this dev machine)
    // just means the physical hands-free loop and `/ptt` replies are both
    // unavailable — the rest of the server (text chat, browser `/voice`,
    // which plays through the browser's own speaker) keeps working.
    let physical_playback = match audio::PlaybackQueue::start_with(&audio_devices) {
        Ok(pq) => Some(Arc::new(pq)),
        Err(e) => {
            tracing::warn!(
                error = %e,
                "failed to open the physical speaker (expected if none is attached) — the \
                 physical hands-free loop and /ptt reply audio will be unavailable"
            );
            None
        }
    };

    let orchestrator_handle = if phone_mic_only {
        tracing::info!(
            "phone-mic mode: physical USB hands-free loop disabled — open the /ptt page on a \
             phone on the same network to use it as the mic instead"
        );
        handsfree.set_stopped(
            "disabled: server started in phone-mic mode (./start.sh phone-mic) — the physical \
             USB mic/speaker loop is intentionally off so it doesn't compete with the phone mic"
                .to_string(),
        );
        None
    } else {
        match physical_playback.clone() {
            Some(playback) => Some(spawn_orchestrator(
                wakeword_paths.clone(),
                db.clone(),
                Arc::clone(&llm_engine),
                Arc::clone(&asr_engine),
                Arc::clone(&tts_engine),
                Arc::clone(&voice_styles),
                Arc::clone(&embedder),
                Arc::clone(&rag_index),
                orchestrator_status.clone(),
                handsfree_transcript.clone(),
                handsfree_response.clone(),
                audio_devices,
                playback,
                Arc::clone(&handsfree),
            )),
            None => {
                handsfree.set_stopped("no physical speaker attached".to_string());
                None
            }
        }
    };

    if headless {
        // No HTTP/HTTPS, no web UI, no Swagger — just the hands-free loop,
        // for running unattended on the robot itself. `listener` is kept
        // alive (never dropped) for the rest of the process's life purely
        // as the single-instance guard from the early bind above; nothing
        // ever accepts a connection on it.
        tracing::info!(
            "headless mode: hands-free loop only, no web server/UI (stop with Ctrl+C or SIGTERM)"
        );
        let _listener_guard = listener;
        shutdown_signal().await;
    } else {
        run_web_server(
            settings, addr, listener, db, llm_engine, asr_engine, tts_engine, voice_styles,
            orchestrator_status, embedder, rag_index, wakeword_paths, handsfree_transcript,
            handsfree_response, handsfree, physical_playback,
        )
        .await;
    }

    // Drop the last references to `asr`/`llm`/etc. so subprocess children
    // (whisper-server, spawned with `kill_on_drop`) actually get killed —
    // `kill_on_drop` only fires on a real Rust `Drop`, which a bare
    // external SIGTERM/SIGKILL never triggers, so without this graceful
    // shutdown path every dev-loop restart orphaned a ~800MB whisper-server
    // process on this already memory-constrained device.
    if let Some(handle) = orchestrator_handle {
        handle.abort();
        let _ = handle.await;
    }
    tracing::info!("shutdown complete");
}

/// Builds and serves the axum app (REST + WebSocket + browser UI + Swagger)
/// over HTTP and HTTPS until a shutdown signal arrives. Split out of `main`
/// purely so `--headless` can skip all of it (and the TLS cert
/// load/generate that comes with it) without a deeply nested `if`.
#[allow(clippy::too_many_arguments)]
async fn run_web_server(
    settings: Settings,
    addr: String,
    listener: tokio::net::TcpListener,
    db: db::Db,
    llm_engine: Arc<llm::LlmEngine>,
    asr_engine: Arc<asr::AsrEngine>,
    tts_engine: Arc<tts::SharedTtsEngine>,
    voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
    orchestrator_status: tokio::sync::broadcast::Sender<orchestrator::State>,
    embedder: Arc<rag::SharedEmbeddingEngine>,
    rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    wakeword_paths: orchestrator::WakewordPaths,
    handsfree_transcript: tokio::sync::broadcast::Sender<String>,
    handsfree_response: tokio::sync::broadcast::Sender<String>,
    handsfree: Arc<state::HandsFreeStatus>,
    physical_playback: Option<Arc<audio::PlaybackQueue>>,
) {
    let state = AppState {
        db,
        llm: llm_engine,
        asr: asr_engine,
        tts: tts_engine,
        voice_styles,
        orchestrator_status,
        embedder,
        rag_index,
        wakeword_paths,
        tls_port: settings.server.tls_port,
        handsfree_transcript,
        handsfree_response,
        handsfree,
        physical_playback,
        models: settings.models.clone(),
    };

    let app = Router::new()
        .route("/api/health", get(routes::health::get_health))
        .route("/api/server-info", get(routes::health::get_server_info))
        .route(
            "/api/handsfree/status",
            get(routes::health::get_handsfree_status),
        )
        .route(
            "/api/config",
            get(routes::config::get_config).put(routes::config::update_config),
        )
        .route("/api/models", get(routes::config::list_models))
        .route(
            "/api/documents",
            get(routes::documents::list_documents).post(routes::documents::upload_document),
        )
        .route(
            "/api/documents/{id}",
            get(routes::documents::get_document).delete(routes::documents::delete_document),
        )
        .route(
            "/api/documents/{id}/extracted",
            get(routes::documents::get_extracted_metadata),
        )
        .route("/api/chat", post(routes::chat::send_message))
        .route(
            "/api/conversations/{id}/messages",
            get(routes::conversations::list_messages),
        )
        .route(
            "/api/conversations/recent",
            get(routes::conversations::get_recent),
        )
        .route("/api/voices", get(routes::voices::list_voices))
        .route(
            "/api/voices/{id}/preview",
            post(routes::voices::preview_voice),
        )
        .route("/ws/chat", get(ws::ws_chat))
        .route("/ws/voice", get(ws::ws_voice))
        .route("/ws/ptt", get(ws::ws_ptt))
        .route("/ws/status", get(ws::ws_status))
        .route("/ws/handsfree", get(ws::ws_handsfree))
        .route(
            "/voice",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/voice.html"))
            }),
        )
        .route(
            "/ptt",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/ptt.html"))
            }),
        )
        .route(
            "/handsfree",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/handsfree.html"))
            }),
        )
        .route(
            "/chat",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/chat.html"))
            }),
        )
        .route(
            "/knowledge",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/knowledge.html"))
            }),
        )
        .route(
            "/config",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/config.html"))
            }),
        )
        .with_state(state)
        .merge(SwaggerUi::new("/swagger-ui").url("/api-docs/openapi.json", ApiDoc::openapi()))
        .fallback_service(ServeDir::new("web/static"))
        .layer(TraceLayer::new_for_http());

    // `listener` was already bound at startup, before the models loaded, so
    // that a duplicate instance fails immediately instead of after a long
    // load — see the bind near the top of `main`.

    // HTTPS alongside plain HTTP: browsers only grant `getUserMedia` mic
    // access on a secure context (`https://` or `http://localhost`), so
    // opening the Jetson's LAN IP for the voice tab needs TLS even though
    // this is a self-signed, offline-only cert.
    let tls_config = tls::load_or_generate()
        .await
        .expect("failed to load/generate self-signed TLS certificate");
    let tls_addr: std::net::SocketAddr = format!("{}:{}", settings.server.host, settings.server.tls_port)
        .parse()
        .expect("invalid tls bind address");

    tracing::info!("fatih-server listening on http://{addr} and https://{tls_addr}");

    let https_handle = axum_server::Handle::new();
    let shutdown_https_handle = https_handle.clone();
    let https_server = axum_server::bind_rustls(tls_addr, tls_config)
        .handle(https_handle)
        .serve(app.clone().into_make_service());

    let http_server = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown_signal().await;
        shutdown_https_handle.graceful_shutdown(Some(std::time::Duration::from_secs(5)));
    });

    let (http_result, https_result) = tokio::join!(http_server, https_server);
    if let Err(e) = http_result {
        tracing::error!(error = %e, "http server error");
    }
    if let Err(e) = https_result {
        tracing::error!(error = %e, "https server error");
    }
}
