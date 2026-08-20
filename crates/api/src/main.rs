mod config;
mod doc;
mod error;
mod routes;
mod state;
mod system_stats;
mod tls;
mod wakeword_models;
mod wakeword_train;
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
    llm: Arc<llm::ChatEngine>,
    asr: Arc<asr::TranscriptionEngine>,
    tts: Arc<tts::SpeechEngine>,
    voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
    embedder: Arc<rag::SharedEmbeddingEngine>,
    rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    status_tx: tokio::sync::broadcast::Sender<orchestrator::State>,
    transcript_bcast: tokio::sync::broadcast::Sender<String>,
    response_bcast: tokio::sync::broadcast::Sender<String>,
    devices: audio::DeviceSelection,
    playback: Arc<audio::PlaybackQueue>,
    handsfree: Arc<state::HandsFreeStatus>,
    mcu: Option<mcu::McuLink>,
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
        mcu: mcu.clone(),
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

/// Opens the microcontroller link if `/config` asks for one.
///
/// Returns `None` on failure rather than aborting startup: a robot that can
/// still see, hear and talk but can't move is far more useful than one that
/// refuses to boot because a USB cable is loose. The reason is logged, and
/// `/config` shows the configured mode either way.
async fn connect_mcu(config: &db::AppConfig) -> Option<mcu::McuLink> {
    let transport = match config.mcu_mode.as_str() {
        "serial" => {
            if config.mcu_port.trim().is_empty() {
                tracing::warn!("MCU mode is 'serial' but no port is configured; motion disabled");
                return None;
            }
            mcu::Transport::Serial {
                port: config.mcu_port.clone(),
                baud: config.mcu_baud,
            }
        }
        "simulated" => mcu::Transport::Simulated,
        _ => return None,
    };
    match mcu::McuLink::connect(transport).await {
        Ok(link) => Some(link),
        Err(e) => {
            tracing::warn!(error = %e, "could not open the MCU link; motion disabled this run");
            None
        }
    }
}

/// Loads the models that are otherwise deferred to first use, in the
/// background, so their cost doesn't land on the first thing the user says.
///
/// Failures are logged and ignored: warm-up is an optimization, and a robot
/// that can still answer (just slower the first time) is better than one that
/// refuses to start because a warm-up request failed.
fn spawn_warmup(
    embedder: Arc<rag::SharedEmbeddingEngine>,
    llm: Arc<llm::ChatEngine>,
    document_count: usize,
) {
    tokio::spawn(async move {
        // A model with no documents never routes, so loading the embedder
        // would be pure waste — that's the case the laziness exists for.
        if document_count > 0 {
            let started = std::time::Instant::now();
            match embedder.embed("warmup".to_string()).await {
                Ok(_) => tracing::info!(
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "RAG embedding model warmed up (first query no longer pays for this)"
                ),
                Err(e) => tracing::warn!(error = %e, "embedding warm-up failed; it will load on first use"),
            }
        } else {
            tracing::info!("no documents ingested; skipping embedding warm-up");
        }

        // One tiny decode so the first real reply doesn't pay CUDA graph
        // setup and KV-cache first-touch costs.
        let started = std::time::Instant::now();
        let cfg = llm::GenerationConfig {
            max_tokens: 1,
            ..llm::GenerationConfig::default()
        };
        let messages = [llm::ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        match llm.generate_chat_stream(&llm::Backend::Local, &messages, cfg) {
            Ok(mut rx) => {
                while rx.recv().await.is_some() {}
                tracing::info!(
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "local LLM warmed up"
                );
            }
            Err(e) => tracing::warn!(error = %e, "LLM warm-up failed; first reply will be slower"),
        }
    });
}

/// Picks the rustls crypto provider for this process, explicitly.
///
/// Two arrive in the dependency tree — `axum-server` (the HTTPS listener)
/// brings `aws-lc-rs`, and `reqwest` (the OpenRouter client) brings `ring`.
/// With more than one compiled in, rustls refuses to guess and every TLS
/// operation panics at runtime with "Call CryptoProvider::install_default()
/// before this point". Choosing here fixes both users at once.
///
/// `aws-lc-rs` rather than `ring` because the HTTPS listener is the load-
/// bearing TLS path: it serves `/ptt` to phones, which browsers require a
/// secure context for. An `Err` means a provider was already installed,
/// which is fine — the point is only that exactly one ends up active.
fn install_crypto_provider() {
    if rustls::crypto::aws_lc_rs::default_provider()
        .install_default()
        .is_err()
    {
        tracing::debug!("a rustls crypto provider was already installed");
    }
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

/// Reads `/proc/meminfo` and refuses to start if available RAM plus free
/// swap is below a safety floor. This board has 7.4GB of unified RAM shared
/// across every model (LLM ~2.5GB, ASR's whisper-server subprocess ~1GB,
/// TTS ~0.5GB, wake word negligible, RAG embeddings loaded lazily — see
/// `SharedEmbeddingEngine`), and has been observed getting OOM-killed by
/// the kernel with no application-level log line at all when something
/// else (most often a concurrent `cargo build`) was also competing for
/// memory. This isn't a guarantee against OOM later — memory pressure can
/// still rise after startup — it just turns "silently vanished" into a
/// clear diagnostic when the starting point is already hopeless.
///
/// A missing/unreadable `/proc/meminfo` (non-Linux, restricted container)
/// just skips the check rather than blocking startup over it.
fn check_available_memory() {
    const MIN_HEADROOM_KIB: u64 = 3_000_000; // ~2.9GB combined RAM+swap floor

    let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
        tracing::warn!("could not read /proc/meminfo; skipping startup memory check");
        return;
    };

    let read_kib = |key: &str| -> u64 {
        meminfo
            .lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    };

    let mem_available_kib = read_kib("MemAvailable:");
    let swap_free_kib = read_kib("SwapFree:");
    let headroom_kib = mem_available_kib + swap_free_kib;

    tracing::info!(
        mem_available_mb = mem_available_kib / 1024,
        swap_free_mb = swap_free_kib / 1024,
        "startup memory headroom check"
    );

    if headroom_kib < MIN_HEADROOM_KIB {
        tracing::error!(
            available_mb = headroom_kib / 1024,
            required_mb = MIN_HEADROOM_KIB / 1024,
            "not enough memory+swap headroom to safely load the LLM/ASR/TTS models — refusing \
             to start rather than risk a silent OOM-kill partway through loading. Free memory \
             first — check what's using it: ps -eo pid,rss,cmd --sort=-rss | head. A common \
             cause on this board: `cargo build`/`cargo check` running at the same time as an \
             already-running robot-server — stop it first with: pkill -x robot-server"
        );
        std::process::exit(1);
    }
}

#[tokio::main]
async fn main() {
    init_logging();

    // No CLI framework — one boolean flag doesn't need one. `--headless`
    // (or `-H`) skips the web server and browser UI entirely: just the
    // physical hands-free loop, for running unattended on the robot itself
    // (see `run.sh`, which is the friendlier way to invoke this).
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
    // ROBOT_ONNX_CPU_ONLY is read directly by tts/rag/wakeword's own
    // `prefer_cuda` helpers (set by `run.sh`'s `cpu` onnx-mode argument);
    // logged here too so the running server's own log confirms which mode
    // it came up in without having to go re-check how it was launched.
    let onnx_gpu = std::env::var_os("ROBOT_ONNX_CPU_ONLY").is_none();
    tracing::info!(headless, phone_mic_only, onnx_gpu, "starting robot-server");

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
                "port {addr} is already in use — another robot-server is probably still \
                 running. Stop it first (pkill -f robot-server), or change [server] port \
                 in config.toml."
            );
            std::process::exit(1);
        }
        Err(e) => {
            tracing::error!(error = %e, "failed to bind {addr}");
            std::process::exit(1);
        }
    };

    // Same "fail fast and obviously" reasoning as the port-bind check above,
    // for memory instead of the port: this board has been observed getting
    // silently OOM-killed by the kernel partway through model loading (zero
    // application-level log line — the process just vanishes). Catching a
    // critically low starting point here trades that for a clear, actionable
    // error. See CLAUDE.md's "Memory footprint and safety" section.
    check_available_memory();
    install_crypto_provider();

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
    let whisper_model_path = if startup_config.asr_model_path.trim().is_empty() {
        settings.models.whisper_model_path.clone()
    } else {
        tracing::info!(
            path = %startup_config.asr_model_path,
            "using ASR model selected via /config (overrides config.toml)"
        );
        startup_config.asr_model_path.clone()
    };

    // `/config`'s per-stage compute device. Restart-only by nature: each of
    // these is fixed when the model loads.
    let llm_on_gpu = startup_config.llm_device != "cpu";
    let stt_on_gpu = startup_config.stt_device != "cpu";
    let tts_on_gpu = startup_config.tts_device != "cpu";
    tracing::info!(
        llm = %startup_config.llm_device,
        stt = %startup_config.stt_device,
        tts = %startup_config.tts_device,
        "compute devices for the offline engines"
    );

    tracing::info!(
        path = %llm_gguf_path,
        device = %startup_config.llm_device,
        "loading LLM model (this can take a while on first load)"
    );
    let llm_engine = match llm::LlmEngine::load(
        Path::new(&llm_gguf_path),
        // 0 offloaded layers == run entirely on the CPU cores.
        if llm_on_gpu { 999 } else { 0 },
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
    // Wrapped in a `ChatEngine` so a turn can be routed to OpenRouter
    // instead without unloading the local model — switching backends in
    // /config is immediate and reversible, unlike changing model *paths*.
    let llm_engine = Arc::new(llm::ChatEngine::new(Arc::new(llm_engine)));
    tracing::info!("LLM model loaded");

    tracing::info!(
        path = %whisper_model_path,
        "starting whisper-server for ASR"
    );
    let asr_engine = asr::AsrEngine::load(
        Path::new(&settings.models.whisper_server_bin),
        Path::new(&whisper_model_path),
        settings.models.whisper_server_port,
        stt_on_gpu,
    )
    .await
    .expect("failed to start whisper-server");
    // Wrapped in a dispatcher so a turn can be transcribed by OpenRouter
    // instead; the local whisper-server keeps running either way, and stays
    // reachable via `.local()` (the `/monitor` page needs its pid).
    let asr_engine = Arc::new(asr::TranscriptionEngine::new(Arc::new(asr_engine)));
    tracing::info!("ASR (whisper-server) ready");

    tracing::info!(dir = %settings.models.tts_model_dir, "loading TTS model");
    let tts_onnx_dir = Path::new(&settings.models.tts_model_dir).join("onnx");
    let tts_engine =
        tts::TtsEngine::load_on(&tts_onnx_dir, tts_on_gpu).expect("failed to load TTS model");
    let tts_engine = Arc::new(tts::SpeechEngine::new(Arc::new(tts::SharedTtsEngine::new(
        tts_engine,
    ))));
    tracing::info!("TTS model loaded");

    let (voices, voice_styles) = discover_voices(&settings.models.tts_model_dir);
    tracing::info!(count = voices.len(), "discovered voice styles");
    db.seed_voices(voices).await.expect("failed to seed voices");
    let voice_styles = Arc::new(voice_styles);

    // Not loaded here — `SharedEmbeddingEngine` loads the ~400-600MB ONNX
    // model lazily, on first actual RAG use (a knowledge-base query or
    // document upload), so plain conversation with no documents ingested
    // never pays for it. See `SharedEmbeddingEngine`'s doc comment. We do
    // still check the files exist now, so a bad `/config` model path is
    // caught at startup rather than surfacing as a silent per-turn RAG
    // failure deep into first use.
    for (label, path) in [
        ("embedding model", embedding_model_path.as_str()),
        (
            "embedding tokenizer",
            settings.models.embedding_tokenizer_path.as_str(),
        ),
    ] {
        if !Path::new(path).exists() {
            tracing::warn!(
                path,
                "{label} file not found — RAG (knowledge-base) queries and document uploads \
                 will fail until this is fixed; the rest of the server is unaffected"
            );
        }
    }
    let embedder = Arc::new(rag::SharedEmbeddingEngine::new_lazy(
        Path::new(&embedding_model_path).to_path_buf(),
        Path::new(&settings.models.embedding_tokenizer_path).to_path_buf(),
    ));
    tracing::info!(
        path = %embedding_model_path,
        "RAG embedding model registered (loads lazily on first knowledge-base use)"
    );

    let initial_index = rag::load_index(&db)
        .await
        .expect("failed to load RAG index from database");
    tracing::info!(
        documents = initial_index.document_count(),
        chunks = initial_index.chunk_count(),
        "RAG index loaded"
    );
    let rag_index = Arc::new(tokio::sync::RwLock::new(initial_index));

    // Warm the lazily-loaded pieces in the background, *after* the server is
    // otherwise ready.
    //
    // "Lazy" was hiding a 6.5s stall in the worst possible place: RAG routing
    // embeds every query once any document exists, so the embedding model
    // actually loaded on the user's *first utterance*, not on some later
    // knowledge-base action. Measured: first chat 10.1s, second 1.2s.
    // Loading it here instead costs nothing at steady state — the GPU is idle
    // right after startup — and keeps the laziness benefit for a robot with
    // no documents at all, which still never pays for it.
    spawn_warmup(Arc::clone(&embedder), Arc::clone(&llm_engine), rag_index.read().await.document_count());

    let wakeword_dir = Path::new(&settings.models.wakeword_model_dir);
    let wakeword_paths = orchestrator::WakewordPaths {
        melspectrogram: wakeword_dir.join("melspectrogram.onnx"),
        embedding: wakeword_dir.join("embedding_model.onnx"),
        classifier: wakeword_dir.join(&settings.models.wakeword_classifier_filename),
    };

    let mcu_link = connect_mcu(&startup_config).await;
    if let Some(link) = mcu_link.as_ref() {
        // A known-good starting pose: neutral face, nothing moving. Without
        // this the robot inherits whatever the firmware was left in.
        link.send(mcu::Command::Stop);
        link.send(mcu::Command::Emotion {
            emotion: mcu::Emotion::Neutral,
        });
    }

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
            "disabled: server started in phone-mic mode (./run.sh phone-mic) — the physical \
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
                mcu_link.clone(),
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
            handsfree_response, handsfree, physical_playback, mcu_link,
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
    llm_engine: Arc<llm::ChatEngine>,
    asr_engine: Arc<asr::TranscriptionEngine>,
    tts_engine: Arc<tts::SpeechEngine>,
    voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
    orchestrator_status: tokio::sync::broadcast::Sender<orchestrator::State>,
    embedder: Arc<rag::SharedEmbeddingEngine>,
    rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    wakeword_paths: orchestrator::WakewordPaths,
    handsfree_transcript: tokio::sync::broadcast::Sender<String>,
    handsfree_response: tokio::sync::broadcast::Sender<String>,
    handsfree: Arc<state::HandsFreeStatus>,
    physical_playback: Option<Arc<audio::PlaybackQueue>>,
    mcu_link: Option<mcu::McuLink>,
) {
    // Started here (not at model-load time) so its first published sample
    // reflects a server that is actually up, and so it can name the ASR
    // subprocess's pid — which only exists once `AsrEngine` has spawned it.
    let system_monitor = system_stats::SystemMonitor::new();
    system_monitor.spawn(asr_engine.local().subprocess_pid());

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
        wakeword_trainer: Arc::new(wakeword_train::WakewordTrainer::new()),
        system_monitor,
        mcu: mcu_link,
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
            "/api/wakeword/retrain",
            post(routes::wakeword::start_retrain).get(routes::wakeword::get_retrain_status),
        )
        .route("/api/wakeword/models", get(routes::wakeword::list_models))
        .route(
            "/api/wakeword/activate",
            post(routes::wakeword::activate_model),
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
        .route("/api/system", get(routes::system::get_system_stats))
        .route("/api/mcu/ports", get(routes::mcu::list_ports))
        .route("/api/mcu/test", post(routes::mcu::test_movement))
        .route(
            "/api/openrouter/models",
            get(routes::openrouter::list_openrouter_models),
        )
        .route(
            "/api/openrouter/test",
            post(routes::openrouter::test_openrouter),
        )
        .route(
            "/api/openrouter/tts-models",
            get(routes::openrouter::list_tts_models),
        )
        .route(
            "/api/openrouter/test-voice",
            post(routes::openrouter::test_openrouter_voice),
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
        .route(
            "/monitor",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/monitor.html"))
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

    tracing::info!("robot-server listening on http://{addr} and https://{tls_addr}");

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
