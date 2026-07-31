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
) -> tokio::task::JoinHandle<()> {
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
        barge_in_debounce_frames: 3,
        trailing_silence_ms: 600,
        min_speech_ms: 200,
        status_tx: Some(status_tx),
        transcript_tx: None,
        response_tx: None,
    };

    tokio::spawn(async move {
        tracing::info!("starting hands-free orchestrator loop");
        if let Err(e) = orchestrator::run(deps).await {
            tracing::warn!(
                error = %e,
                "hands-free orchestrator loop stopped (expected if no mic/speaker is attached)"
            );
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

    let settings =
        Settings::load("config.toml", "config.example.toml").expect("failed to load config.toml");

    let db = db::Db::open(&settings.database.path).expect("failed to open database");

    tracing::info!(
        path = %settings.models.llm_gguf_path,
        "loading LLM model (this can take a while on first load)"
    );
    let llm_engine = llm::LlmEngine::load(
        Path::new(&settings.models.llm_gguf_path),
        999,
        NonZeroU32::new(4096).expect("4096 is nonzero"),
    )
    .expect("failed to load LLM model");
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
        Path::new(&settings.models.embedding_model_path),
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

    let state = AppState {
        db: db.clone(),
        llm: Arc::clone(&llm_engine),
        asr: Arc::clone(&asr_engine),
        tts: Arc::clone(&tts_engine),
        voice_styles: Arc::clone(&voice_styles),
        orchestrator_status: orchestrator_status.clone(),
        embedder: Arc::clone(&embedder),
        rag_index: Arc::clone(&rag_index),
        wakeword_paths: wakeword_paths.clone(),
        tls_port: settings.server.tls_port,
    };

    let orchestrator_handle = spawn_orchestrator(
        wakeword_paths,
        db,
        llm_engine,
        asr_engine,
        tts_engine,
        voice_styles,
        embedder,
        rag_index,
        orchestrator_status,
    );

    let app = Router::new()
        .route("/api/health", get(routes::health::get_health))
        .route("/api/server-info", get(routes::health::get_server_info))
        .route(
            "/api/config",
            get(routes::config::get_config).put(routes::config::update_config),
        )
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
        .route("/ws/status", get(ws::ws_status))
        .route(
            "/voice",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/voice.html"))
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

    let addr = format!("{}:{}", settings.server.host, settings.server.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("failed to bind listener");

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

    // Drop the last references to `asr`/`llm`/etc. so subprocess children
    // (whisper-server, spawned with `kill_on_drop`) actually get killed —
    // `kill_on_drop` only fires on a real Rust `Drop`, which a bare
    // external SIGTERM/SIGKILL never triggers, so without this graceful
    // shutdown path every dev-loop restart orphaned a ~800MB whisper-server
    // process on this already memory-constrained device.
    orchestrator_handle.abort();
    let _ = orchestrator_handle.await;
    tracing::info!("shutdown complete");
}
