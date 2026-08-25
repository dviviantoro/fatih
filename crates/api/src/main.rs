mod config;
mod doc;
mod error;
mod gguf;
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
    wakeword_on_gpu: bool,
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
        wakeword_on_gpu,
        mcu: mcu.clone(),
        wake_debounce_frames: 2,
        status_tx: Some(status_tx),
        transcript_tx: Some(transcript_tx),
        response_tx: Some(response_tx),
    };

    tokio::spawn(async move {
        // Supervised, because when this loop exits the robot goes *permanently
        // deaf* — no wake word, no voice, for the rest of the process's life.
        // It used to exit on the first error of any kind and log it as
        // "expected if no mic/speaker is attached", which made a genuine
        // `CUDNN failure 4000` from the wake-word engine read like a benign
        // hardware-absent notice.
        //
        // An `Audio` error really is the "no mic plugged in" case and is not
        // worth retrying. Anything else — a transient inference or GPU-memory
        // failure — is worth another attempt before giving up on voice.
        const MAX_ATTEMPTS: u32 = 3;
        let mut attempt = 0;
        loop {
            attempt += 1;
            tracing::info!(attempt, "starting hands-free orchestrator loop");
            match orchestrator::run(deps.clone(), devices.clone(), Arc::clone(&playback)).await {
                Ok(()) => {
                    handsfree.set_stopped("hands-free loop exited".to_string());
                    return;
                }
                Err(e @ orchestrator::OrchestratorError::Audio(_)) => {
                    tracing::warn!(
                        error = %e,
                        "hands-free loop stopped: no usable microphone or speaker. This is \
                         expected on a machine with no audio hardware attached; check \
                         `[audio] input_device` in config.toml otherwise."
                    );
                    handsfree.set_stopped(e.to_string());
                    return;
                }
                Err(e) if attempt < MAX_ATTEMPTS => {
                    tracing::error!(
                        error = %e,
                        attempt,
                        "hands-free loop failed — this is NOT a missing-microphone condition. \
                         Restarting it; the robot is deaf until it comes back."
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(2 * attempt as u64)).await;
                }
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        attempts = attempt,
                        "hands-free loop failed repeatedly and has been given up on. The robot \
                         will not respond to its wake word until robot-server is restarted."
                    );
                    handsfree.set_stopped(e.to_string());
                    return;
                }
            }
        }
    })
}

/// Runs deep extraction for every document waiting on it, then re-execs back
/// into normal mode.
///
/// Loads exactly two things: the extraction LLM and the embedding model. No
/// TTS, no whisper, no wake word, no orchestrator — that is the entire point,
/// and it is what leaves room for a model several times larger than the one
/// that normally fits.
///
/// Never returns: it always ends in a re-exec (or an exit if that fails), so
/// the robot comes back to a normal, fully-loaded state either way. A failure
/// on one document is logged and the pass moves on — one unparseable PDF must
/// not strand the rest of the queue, or leave the robot sitting in extraction
/// mode.
async fn run_extraction_pass(db: &db::Db, settings: &Settings, config: &db::AppConfig) {
    let started = std::time::Instant::now();

    let pending = match db.list_documents_awaiting_extraction().await {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(error = %e, "could not list documents awaiting extraction");
            Vec::new()
        }
    };
    tracing::info!(documents = pending.len(), "deep extraction pass starting");

    let mut docs_done = 0usize;
    let mut chunks_done = 0usize;

    if !pending.is_empty() {
        // Empty means "reuse the chat model", which makes the feature a no-op
        // improvement rather than a hard error on a fresh install.
        let model_path = if config.extraction_llm_model_path.trim().is_empty() {
            settings.models.llm_gguf_path.clone()
        } else {
            config.extraction_llm_model_path.clone()
        };
        let n_ctx = NonZeroU32::new(config.llm_n_ctx as u32)
            .unwrap_or_else(|| NonZeroU32::new(2048).expect("2048 is nonzero"));

        tracing::info!(path = %model_path, "loading extraction model (nothing else is resident)");
        let engine = match llm::LlmEngine::load(Path::new(&model_path), 999, n_ctx) {
            Ok(e) => Some(e),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "extraction model failed on the GPU; retrying on CPU. This is slow but \
                     ingestion is a batch job, so slow is usually acceptable."
                );
                llm::LlmEngine::load(Path::new(&model_path), 0, n_ctx).ok()
            }
        };

        match engine {
            None => tracing::error!(
                path = %model_path,
                "extraction model would not load on GPU or CPU; leaving documents queued"
            ),
            Some(engine) => {
                let llm = Arc::new(llm::ChatEngine::new(Arc::new(engine)));
                let embedder = Arc::new(rag::SharedEmbeddingEngine::new_lazy(
                    std::path::PathBuf::from(&settings.models.embedding_model_path),
                    std::path::PathBuf::from(&settings.models.embedding_tokenizer_path),
                    config.rag_device != "cpu",
                ));

                for (id, title) in &pending {
                    tracing::info!(document_id = %id, title = %title, "extracting");
                    let mut last_logged = 0usize;
                    let mut progress = |done: usize, total: usize| {
                        // Per-chunk logging would be noise on a long document;
                        // every tenth is enough to see it is alive.
                        if done == total || done - last_logged >= 10 {
                            last_logged = done;
                            tracing::info!(document_id = %id, done, total, "extraction progress");
                        }
                    };
                    match rag::extract_pending_metadata(db, &llm, &embedder, id, &mut progress).await
                    {
                        Ok(()) => {
                            docs_done += 1;
                            chunks_done += db.list_chunk_texts(id).await.map(|c| c.len()).unwrap_or(0);
                            tracing::info!(document_id = %id, "extraction complete");
                        }
                        Err(e) => {
                            tracing::error!(document_id = %id, error = %e, "extraction failed");
                            // Cleared regardless, so a document that fails
                            // repeatedly does not re-trigger the pass forever.
                            let _ = db.set_awaiting_extraction(id, false).await;
                        }
                    }
                }
            }
        }
    }

    let elapsed = started.elapsed();
    let report = format!(
        "{docs_done} document(s), {chunks_done} chunk(s), {:.0}s",
        elapsed.as_secs_f64()
    );
    tracing::info!(report = %report, "deep extraction pass finished; restarting normally");
    // Stored so the UI can report what happened after the restart — the pass
    // has no web server of its own to report through.
    let _ = db
        .update_config(db::AppConfigUpdate {
            last_extraction_report: Some(report),
            ..Default::default()
        })
        .await;

    // Come back as a genuinely NEW process — spawn and exit, not `exec`.
    //
    // This is the one place re-exec is the wrong tool, and it took a measured
    // failure to see why. `exec` keeps the same PID and, crucially, the same
    // open file descriptors: the CUDA driver handle survives into the new
    // image, so the GPU carveout the extraction model was holding is never
    // released. Measured after the first attempt — 5,249MB of `MemAvailable`
    // on the way back, and *both* the LLM and whisper still refused the GPU.
    // Waiting longer cannot fix that, because nothing is pending; the memory
    // is simply still attributed to a handle we carried across.
    //
    // Exiting drops every descriptor and lets the driver reclaim properly, so
    // the replacement starts from a clean slate. It survives our exit by being
    // reparented to init — deliberately *not* given `PR_SET_PDEATHSIG`, unlike
    // the whisper-server child.
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(error = %e, "cannot resolve own executable to restart");
            return;
        }
    };
    // Drop `--extract-only` so the replacement comes back as a normal server.
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--extract-only")
        .collect();

    let _ = std::process::Command::new("sync").status();

    // Launched via `sh -c 'sleep N; exec ...'` so the replacement starts
    // *after* this process is gone.
    //
    // Everything this process inherited across the re-exec into
    // `--extract-only` is still held right now — including the listening
    // socket on the web port, which is not CLOEXEC. Spawning the replacement
    // directly meant it raced us and died on "port 8080 is already in use",
    // leaving nothing running at all. The same inheritance is why the GPU
    // carveout was never released; both only clear when this image exits.
    let quoted: Vec<String> = std::iter::once(exe.to_string_lossy().into_owned())
        .chain(args.iter().cloned())
        .map(|a| format!("'{}'", a.replace('\'', r"'\''")))
        .collect();
    // 25s, not 5. Measured: at 5s the replacement started while the driver was
    // still reclaiming the extraction model's ~5GB, and the LLM lost the GPU
    // on the way back — 13s per reply instead of 3.5s. Extraction itself takes
    // minutes, so this delay is free in context.
    let script = format!("sleep 25; exec {}", quoted.join(" "));
    let mut cmd = std::process::Command::new("sh");
    cmd.arg("-c").arg(&script);
    #[cfg(target_os = "linux")]
    unsafe {
        use std::os::unix::process::CommandExt;
        // New session, so the replacement is not killed along with whatever
        // process group this pass was started in.
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                // Already a session leader is fine; anything else is not worth
                // failing the restart over.
                let e = std::io::Error::last_os_error();
                if e.raw_os_error() != Some(libc::EPERM) {
                    return Err(e);
                }
            }
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(child) => {
            tracing::info!(pid = child.id(), "spawned a fresh server; this process now exits so \
                                              the GPU driver releases the extraction model");
            // Exit rather than fall through: the whole point is for this
            // process image to go away.
            std::process::exit(0);
        }
        Err(e) => tracing::error!(error = %e, "failed to spawn the replacement server"),
    }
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
    tts: Arc<tts::SpeechEngine>,
    voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
    document_count: usize,
    rag_idle_unload_seconds: i64,
) {
    tokio::spawn(async move {
        // Warm-up order is the OPPOSITE of load order, deliberately.
        //
        // At *load* time TTS goes first because ORT's allocator is
        // all-or-nothing and otherwise never gets the GPU at all. At *warm-up*
        // time the priority inverts, because the two engines fail differently:
        // llama.cpp calls `abort()` on a CUDA OOM (ggml-cuda.cu's error path)
        // and takes the whole process with it, while ORT returns a `Result`
        // that the retry below can absorb. Warming TTS first was observed
        // doing exactly that — its arena grew to fit a real sentence, then
        // llama.cpp's first decode could not get its compute buffers and the
        // server died with `CUDA error: out of memory`.
        //
        // So the engine that cannot fail safely goes first and takes what it
        // needs; the one that can is asked afterwards, and retries.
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

        if let Some(style) = voice_styles.values().next().cloned() {
            let started = std::time::Instant::now();
            // Retried, because this specific allocation is racy rather than
            // impossible. The first inference lazily calls `cublasCreate`, and
            // doing that immediately after llama.cpp has finished claiming its
            // weights and KV cache reliably lost with `CUBLAS failure 3` — yet
            // the very next attempt a moment later succeeds. Without the retry
            // the warm-up silently gave up and the first real sentence paid
            // ~0.88s instead of ~0.18s.
            let mut attempt = 0;
            loop {
                attempt += 1;
                match tts
                    .synthesize(
                        &tts::Backend::Local,
                        // A sentence-length phrase at the default step count,
                        // not "hi" at one step: cuDNN picks convolution
                        // algorithms per input shape, so warming a degenerate
                        // shape leaves the real one cold. With a token warm-up
                        // the first true sentence still cost 0.88s against a
                        // 0.20s steady state.
                        "Hello, this is a warm up sentence.".to_string(),
                        "en".to_string(),
                        Arc::clone(&style),
                        8,
                        1.0,
                    )
                    .await
                {
                    Ok(_) => {
                        tracing::info!(
                            elapsed_ms = started.elapsed().as_millis() as u64,
                            attempts = attempt,
                            "TTS warmed up (first spoken reply no longer pays first-touch)"
                        );
                        break;
                    }
                    Err(e) if attempt < 4 => {
                        tracing::debug!(
                            error = %e,
                            attempt,
                            "TTS warm-up attempt failed (GPU memory still settling); retrying"
                        );
                        tokio::time::sleep(std::time::Duration::from_millis(750)).await;
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            attempts = attempt,
                            "TTS warm-up failed; the first spoken reply will be slower"
                        );
                        break;
                    }
                }
            }
        }

        // A model with no documents never routes, so loading the embedder
        // would be pure waste — that's the case the laziness exists for.
        //
        // Idle eviction makes this a genuine trade rather than a free win: if
        // nobody asks a knowledge question within the idle window, warming up
        // just loads ~450MB and then throws it away again, having spent the
        // time twice. Warming is still worth it when the window is long enough
        // to plausibly cover someone actually using the robot after it boots;
        // below that, skip it and let the first real query pay.
        const WARMUP_WORTH_IT_ABOVE: i64 = 120;
        let evicts_too_soon = rag_idle_unload_seconds > 0
            && rag_idle_unload_seconds < WARMUP_WORTH_IT_ABOVE;
        if evicts_too_soon {
            tracing::info!(
                rag_idle_unload_seconds,
                "skipping embedding warm-up: the idle window would evict it before first use"
            );
        } else if document_count > 0 {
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
    let mut filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .with_env_var("RUST_LOG")
        .from_env_lossy()
        // Noisy dependencies: only complain when something is actually wrong.
        .add_directive("llama-cpp-2=warn".parse().expect("static directive"))
        .add_directive("hyper=warn".parse().expect("static directive"))
        .add_directive("hyper_util=warn".parse().expect("static directive"))
        .add_directive("reqwest=warn".parse().expect("static directive"))
        .add_directive("tower_http=warn".parse().expect("static directive"));

    // `ort::ep` (ort-2.0.0-rc.13's `src/ep/mod.rs::apply_execution_providers`)
    // logs an ERROR+WARN pair on every ONNX session creation when an
    // execution provider fails to register. When the CUDA-enabled ONNX
    // Runtime isn't installed that is expected and already handled (we fall
    // back to CPU), but it repeats per session — TTS alone creates four —
    // and reads as a real failure on every startup, so it's silenced by
    // default.
    //
    // **But it is the only report of *why* an EP failed**, so silencing it
    // unconditionally makes a genuinely broken GPU setup indistinguishable
    // from a working one. That cost was paid for real: after installing a
    // CUDA-enabled ONNX Runtime, TTS still ran on CPU and this filter hid
    // the reason. So the suppression yields whenever `RUST_LOG` mentions
    // `ort` explicitly — `RUST_LOG=info,ort=debug ./run.sh all` restores
    // full EP diagnostics without a rebuild.
    let wants_ort_logs = std::env::var("RUST_LOG")
        .map(|v| v.contains("ort"))
        .unwrap_or(false);
    if !wants_ort_logs {
        filter = filter
            .add_directive("ort=warn".parse().expect("static directive"))
            .add_directive("ort::ep=off".parse().expect("static directive"));
    }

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
/// `MemAvailable` in MB, or 0 if `/proc/meminfo` can't be read.
///
/// Used by the extraction pass to wait for the big model's memory to actually
/// come back before re-exec'ing into a process that needs most of it.
fn available_memory_mb() -> u64 {
    let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    meminfo
        .lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kib| kib / 1024)
        .unwrap_or(0)
}

fn check_available_memory() {
    const MIN_HEADROOM_KIB: u64 = 3_000_000; // ~2.9GB combined RAM+swap floor
    /// Real RAM wanted before loading, separate from the RAM+swap floor above:
    /// roughly the LLM (~2.5GB) plus TTS (~0.4GB) plus working room. Advisory,
    /// not fatal — see the warning below for why swap can't substitute here.
    const MIN_GPU_RESIDENT_KIB: u64 = 3_400_000; // ~3.2GB of actual RAM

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

    // Swap deliberately does NOT count toward this one. CUDA allocations are
    // pinned and non-pageable, so a GPU-resident model can only be backed by
    // real RAM — no amount of free swap helps it. Counting swap here is what
    // let the server start cleanly into a state where the LLM fit but TTS
    // could not get even a 4MB GPU block, and silently ran ~12x slower on the
    // CPU instead. Warn rather than exit: the CPU fallbacks are real and the
    // robot still works, just slowly.
    if mem_available_kib < MIN_GPU_RESIDENT_KIB {
        tracing::warn!(
            mem_available_mb = mem_available_kib / 1024,
            recommended_mb = MIN_GPU_RESIDENT_KIB / 1024,
            "low free RAM for the GPU-resident models. Swap cannot back GPU memory, so \
             stages may quietly fall back to the CPU (TTS especially: ~2.5s vs ~0.20s per \
             sentence). Check what's holding RAM: ps -eo pid,rss,cmd --sort=-rss | head"
        );
    }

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
    // Internal: set by the /api/documents/extract endpoint when it re-execs.
    // Not documented in run.sh because starting the server this way by hand
    // would run a pass and then re-exec into normal mode, which is a strange
    // thing to ask for deliberately.
    let extract_only = std::env::args().any(|a| a == "--extract-only");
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
    let rag_on_gpu = startup_config.rag_device != "cpu";
    // Opt-IN, not opt-out: this one defaults to CPU. See
    // `wakeword::WakewordEngine::load_on`.
    let wakeword_on_gpu = startup_config.wakeword_device == "gpu";
    tracing::info!(
        llm = %startup_config.llm_device,
        stt = %startup_config.stt_device,
        tts = %startup_config.tts_device,
        rag = %startup_config.rag_device,
        wakeword = %startup_config.wakeword_device,
        "compute devices for the offline engines"
    );

    // Deep-extraction pass: load a big LLM and nothing else, fill in the
    // metadata for every document waiting on it, then re-exec back to normal.
    //
    // This runs as a distinct process mode rather than by unloading engines
    // in place because `exec` hands every byte back to the kernel — weights,
    // KV cache, CUDA contexts, the lot — with no unload path to get subtly
    // wrong. The cost is that the robot is unavailable for the length of the
    // pass, which is the trade the feature exists to make.
    if extract_only {
        run_extraction_pass(&db, &settings, &startup_config).await;
        // `run_extraction_pass` re-execs and never returns; this is only
        // reached if that failed, in which case exiting is right — the parent
        // shell can restart us normally.
        return;
    }

    // TTS loads FIRST, ahead of the LLM, and that ordering is load-bearing.
    //
    // It used to load last and consequently never got the GPU: by then
    // llama.cpp holds ~2.5GB of this board's shared 7.4GB pool and ORT's
    // `BFCArena` could not obtain even a 4MB block, so TTS silently fell back
    // to the CPU — a measured 2.5s per sentence against 0.20s on the GPU.
    // TTS needs only ~380MB of ONNX weights and its allocator is rigid
    // (all-or-nothing); llama.cpp is far more accommodating of a tight pool
    // and degrades gracefully by leaving layers on the CPU via
    // `n_gpu_layers`. So the inflexible allocator goes first.
    tracing::info!(dir = %settings.models.tts_model_dir, "loading TTS model");
    let tts_onnx_dir = Path::new(&settings.models.tts_model_dir).join("onnx");
    // Retry on the CPU if a GPU load fails. On this board the GPU shares the
    // 7.4GB system pool with llama.cpp's ~2.5GB of weights and KV cache, so
    // "TTS won't fit on the GPU" is a routine, recoverable condition — not a
    // reason to take the whole robot down. It used to `.expect()` here, which
    // turned a tight-memory moment into a dead server that could not even
    // serve `/config` for the user to switch the device back.
    let mut tts_actual_device = if tts_on_gpu { "gpu" } else { "cpu" };
    let tts_engine = match tts::TtsEngine::load_on(&tts_onnx_dir, tts_on_gpu) {
        Ok(engine) => engine,
        Err(e) if tts_on_gpu => {
            tracing::warn!(
                error = %e,
                "TTS failed to load on the GPU; retrying on CPU. Speech will be roughly 12x \
                 slower per sentence (~2.5s vs ~0.20s). Free memory and restart, or set \
                 /config's text-to-speech compute device to CPU to silence this."
            );
            tts_actual_device = "cpu";
            match tts::TtsEngine::load_on(&tts_onnx_dir, false) {
                Ok(engine) => engine,
                Err(e) => {
                    tracing::error!(error = %e, "failed to load the TTS model on CPU as well");
                    std::process::exit(1);
                }
            }
        }
        Err(e) => {
            tracing::error!(error = %e, "failed to load the TTS model");
            std::process::exit(1);
        }
    };
    let tts_engine = Arc::new(tts::SpeechEngine::new(Arc::new(tts::SharedTtsEngine::new(
        tts_engine,
    ))));
    tracing::info!(device = tts_actual_device, "TTS model loaded");

    // ASR loads BEFORE the LLM, for the same reason TTS does — see the note
    // above. whisper.cpp's CUDA allocator is all-or-nothing: it either gets
    // its weights *and* KV *and* compute buffers on the GPU or the whole
    // engine falls back to the CPU. llama.cpp is the accommodating one, able
    // to leave layers on the CPU via `n_gpu_layers` and carry on.
    //
    // Loading it last put it behind ~2.3GB of llama.cpp and it failed on a
    // 92MB buffer, dropping transcription to the CPU — which for `medium`
    // means roughly 8-11s per utterance instead of 0.54s. Degrading a few
    // LLM layers to the CPU instead costs a fraction of that.
    tracing::info!(
        path = %whisper_model_path,
        "starting whisper-server for ASR"
    );
    // Same reasoning as the TTS and LLM fallbacks above, and the same failure
    // this used to cause: a bigger whisper model (small/medium/turbo) asks the
    // CUDA allocator for its KV and compute buffers *after* TTS and the LLM
    // have taken theirs, so on this shared 7.4GB pool it is the stage most
    // likely to be refused. `.expect()` here turned that recoverable shortage
    // into a panic that killed the whole server — leaving no `/config` to pick
    // a smaller model from, which is exactly the model-switching workflow the
    // STT tab's dropdown exists for. Degrade to CPU instead and say so.
    let asr_engine = match asr::AsrEngine::load(
        Path::new(&settings.models.whisper_server_bin),
        Path::new(&whisper_model_path),
        settings.models.whisper_server_port,
        stt_on_gpu,
    )
    .await
    {
        Ok(engine) => engine,
        Err(e) if stt_on_gpu => {
            tracing::warn!(
                error = %e,
                "whisper-server failed to start on the GPU (usually memory pressure — the \
                 GPU shares system RAM on this board); retrying on CPU. Transcription will \
                 be markedly slower, especially for models above `base`. Pick a smaller ASR \
                 or LLM model in /config, or free memory and restart."
            );
            // The failed child is killed as its `Child` drops (`kill_on_drop`),
            // but that is asynchronous — give the port a moment to be released
            // before rebinding it.
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            match asr::AsrEngine::load(
                Path::new(&settings.models.whisper_server_bin),
                Path::new(&whisper_model_path),
                settings.models.whisper_server_port,
                false,
            )
            .await
            {
                Ok(engine) => engine,
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        "failed to start whisper-server on CPU as well — check the model and \
                         binary paths in config.toml, and what is holding memory: \
                         ps -eo pid,rss,cmd --sort=-rss | head"
                    );
                    std::process::exit(1);
                }
            }
        }
        Err(e) => {
            tracing::error!(error = %e, "failed to start whisper-server");
            std::process::exit(1);
        }
    };
    // Wrapped in a dispatcher so a turn can be transcribed by OpenRouter
    // instead; the local whisper-server keeps running either way, and stays
    // reachable via `.local()` (the `/monitor` page needs its pid).
    let asr_engine = Arc::new(asr::TranscriptionEngine::new(Arc::new(asr_engine)));
    tracing::info!("ASR (whisper-server) ready");

    tracing::info!(
        path = %llm_gguf_path,
        device = %startup_config.llm_device,
        "loading LLM model (this can take a while on first load)"
    );
    // `/config`'s LLM context window. Restart-only, like the model path
    // and device right above it. `get_config` already clamps this to a
    // sane range, so the fallback only covers a 0 slipping through.
    let llm_n_ctx = NonZeroU32::new(startup_config.llm_n_ctx as u32)
        .unwrap_or_else(|| NonZeroU32::new(2048).expect("2048 is nonzero"));
    // 0 offloaded layers == run entirely on the CPU cores.
    let llm_engine = match llm::LlmEngine::load(
        Path::new(&llm_gguf_path),
        if llm_on_gpu { 999 } else { 0 },
        llm_n_ctx,
    ) {
        Ok(engine) => engine,
        // Same reasoning as the TTS fallback above: on this board the GPU
        // shares one pool with everything else, so "the KV cache would not
        // fit" is a memory-pressure condition, not a broken install. This
        // used to `std::process::exit(1)` and really did take the whole
        // server down — leaving no `/config` to change the device from, which
        // is the worst possible response to a recoverable shortage.
        Err(e) if llm_on_gpu => {
            // Try the GPU a couple more times before conceding. A GPU load
            // that fails here is usually *transient* on this board — the
            // driver reclaiming a previous process's allocation, which takes
            // seconds — and conceding immediately costs about 4x on every
            // reply until the next restart. Falling back to the CPU is the
            // right answer eventually, just not instantly.
            let mut retried = None;
            for attempt in 1..=3 {
                std::thread::sleep(std::time::Duration::from_secs(6));
                tracing::info!(
                    attempt,
                    available_mb = available_memory_mb(),
                    "retrying the LLM on the GPU before falling back to CPU"
                );
                if let Ok(engine) = llm::LlmEngine::load(Path::new(&llm_gguf_path), 999, llm_n_ctx)
                {
                    retried = Some(engine);
                    break;
                }
            }
            if let Some(engine) = retried {
                tracing::info!("LLM loaded on the GPU after a retry");
                engine
            } else {
            tracing::warn!(
                error = %e,
                "LLM failed to load on the GPU (usually memory pressure — the GPU shares \
                 system RAM on this board); retrying on CPU. Replies will be markedly \
                 slower. Free memory and restart, or lower /config's LLM context window."
            );
            match llm::LlmEngine::load(Path::new(&llm_gguf_path), 0, llm_n_ctx) {
                Ok(engine) => engine,
                Err(e) => {
                    // Do not give up yet. This is now reachable from a
                    // *transient* shortage rather than a broken install: the
                    // deep-extraction pass re-execs straight out of a process
                    // that was holding several gigabytes, and a driver that
                    // has not finished reclaiming leaves both GPU and CPU
                    // loads failing for a few seconds. Exiting there killed
                    // the robot immediately after a successful extraction.
                    tracing::warn!(
                        error = %e,
                        available_mb = available_memory_mb(),
                        "LLM failed on GPU and CPU; waiting for memory and retrying"
                    );
                    let mut recovered = None;
                    for attempt in 1..=6 {
                        std::thread::sleep(std::time::Duration::from_secs(5));
                        let available_mb = available_memory_mb();
                        tracing::info!(attempt, available_mb, "retrying LLM load");
                        if let Ok(engine) =
                            llm::LlmEngine::load(Path::new(&llm_gguf_path), 0, llm_n_ctx)
                        {
                            recovered = Some(engine);
                            break;
                        }
                    }
                    match recovered {
                        Some(engine) => {
                            tracing::warn!(
                                "LLM recovered on the CPU after waiting. Replies will be slow \
                                 until the next restart with a clear pool."
                            );
                            engine
                        }
                        None => {
                            tracing::error!(
                                "failed to load the LLM model after repeated attempts — check \
                                 what is holding memory: ps -eo pid,rss,cmd --sort=-rss | head"
                            );
                            std::process::exit(1);
                        }
                    }
                }
            }
            }
        }
        Err(e) => {
            tracing::error!(error = %e, "failed to load the LLM model");
            std::process::exit(1);
        }
    };
    // Wrapped in a `ChatEngine` so a turn can be routed to OpenRouter
    // instead without unloading the local model — switching backends in
    // /config is immediate and reversible, unlike changing model *paths*.
    let llm_engine = Arc::new(llm::ChatEngine::new(Arc::new(llm_engine)));
    tracing::info!("LLM model loaded");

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
        rag_on_gpu,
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
    spawn_warmup(
        Arc::clone(&embedder),
        Arc::clone(&llm_engine),
        Arc::clone(&tts_engine),
        Arc::clone(&voice_styles),
        rag_index.read().await.document_count(),
        startup_config.rag_idle_unload_seconds,
    );

    // Give the RAG embedding model's ~450MB back when nobody is asking
    // knowledge questions. Lazy loading kept plain conversation from ever
    // paying for it; this also stops a single question from pinning it for the
    // rest of the process's life. See `SharedEmbeddingEngine::unload_if_idle`.
    if startup_config.rag_idle_unload_seconds > 0 {
        let embedder_reaper = Arc::clone(&embedder);
        let db_reaper = db.clone();
        tokio::spawn(async move {
            // Checked far more often than the window itself so the actual
            // unload lands close to the deadline rather than up to a whole
            // window late, while still being a no-op lock-and-compare.
            const TICK: std::time::Duration = std::time::Duration::from_secs(15);
            loop {
                tokio::time::sleep(TICK).await;
                // Re-read per tick rather than capturing the startup value:
                // this is one of the few settings that genuinely is
                // hot-reloadable, since nothing about it is baked into a
                // loaded model.
                let idle_secs = match db_reaper.get_config().await {
                    Ok(c) => c.rag_idle_unload_seconds,
                    Err(_) => continue,
                };
                if idle_secs <= 0 {
                    continue;
                }
                let idle = std::time::Duration::from_secs(idle_secs as u64);
                if embedder_reaper.unload_if_idle(idle) {
                    tracing::info!(
                        idle_secs,
                        "unloaded the RAG embedding model after idle; it will reload on the \
                         next knowledge-base query"
                    );
                }
            }
        });
    }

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
                wakeword_on_gpu,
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
            tts_actual_device, orchestrator_status, embedder, rag_index, wakeword_paths,
            wakeword_on_gpu, handsfree_transcript, handsfree_response, handsfree, physical_playback, mcu_link,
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
    // Device the TTS engine actually loaded on, which can differ from the
    // configured one after a GPU-memory fallback — see `AppState`.
    tts_actual_device: &'static str,
    orchestrator_status: tokio::sync::broadcast::Sender<orchestrator::State>,
    embedder: Arc<rag::SharedEmbeddingEngine>,
    rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    wakeword_paths: orchestrator::WakewordPaths,
    wakeword_on_gpu: bool,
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
        tts_device_in_use: tts_actual_device,
        orchestrator_status,
        embedder,
        rag_index,
        wakeword_paths,
        wakeword_on_gpu,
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
            get(routes::documents::list_documents)
                .post(routes::documents::upload_document)
                // Scoped to this one route rather than the whole router: only
                // document upload has any business accepting a body this size,
                // and axum's 2MB default silently rejected every real PDF with
                // an unhelpful multipart parse error.
                .layer(axum::extract::DefaultBodyLimit::max(
                    routes::documents::MAX_UPLOAD_BYTES,
                )),
        )
        .route(
            "/api/documents/{id}",
            get(routes::documents::get_document).delete(routes::documents::delete_document),
        )
        .route(
            "/api/documents/{id}/reingest",
            post(routes::documents::reingest_document),
        )
        .route(
            "/api/documents/{id}/file",
            get(routes::documents::get_document_file),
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
        .route(
            "/api/system/restart",
            axum::routing::post(routes::system::restart_server),
        )
        .route(
            "/api/documents/extract",
            post(routes::system::start_extraction),
        )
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
            "/headless",
            get(|| async {
                axum::response::Html(include_str!("../../../web/static/headless.html"))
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
