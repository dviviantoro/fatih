use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::config::ModelSettings;

/// Liveness of the physical (USB mic/speaker) hands-free loop, surfaced to
/// the `/handsfree` page so a missing or misconfigured audio device shows up
/// in the UI as an explanation instead of the page just sitting there silent.
pub struct HandsFreeStatus {
    running: AtomicBool,
    /// Why it stopped, if it did.
    error: Mutex<Option<String>>,
    pub input_device: String,
    pub output_device: String,
}

impl HandsFreeStatus {
    pub fn new(input_device: String, output_device: String) -> Self {
        Self {
            running: AtomicBool::new(true),
            error: Mutex::new(None),
            input_device,
            output_device,
        }
    }

    pub fn set_stopped(&self, reason: String) {
        self.running.store(false, Ordering::Relaxed);
        if let Ok(mut slot) = self.error.lock() {
            *slot = Some(reason);
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }
}

#[derive(Clone)]
pub struct AppState {
    pub db: db::Db,
    /// Dispatches each turn to the local llama.cpp engine or to OpenRouter,
    /// per `/config`'s "LLM backend" setting. The local engine stays loaded
    /// either way — see `llm::ChatEngine`.
    pub llm: Arc<llm::ChatEngine>,
    /// Dispatches transcription to the local `whisper-server` or to
    /// OpenRouter, per `/config`'s "Speech-to-text backend". The local engine
    /// stays running either way — see `asr::TranscriptionEngine`.
    pub asr: Arc<asr::TranscriptionEngine>,
    /// Dispatches synthesis to local Supertonic or OpenRouter, per
    /// `/config`'s "Text-to-speech backend" — see `tts::SpeechEngine`.
    pub tts: Arc<tts::SpeechEngine>,
    pub voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
    /// The device the local TTS engine **actually** loaded on (`"gpu"` or
    /// `"cpu"`), which is not always the one `/config` asked for: a GPU load
    /// can fail on memory pressure and fall back to the CPU, costing roughly
    /// 12x per sentence (~2.5s vs ~0.20s). Surfaced through `/api/health` so
    /// that degradation is visible instead of hiding in the startup log.
    pub tts_device_in_use: &'static str,
    /// Broadcasts hands-free orchestrator state transitions (wake/listen/
    /// speak/...) for the `/ws/status` dashboard feed. Present even when the
    /// orchestrator loop itself isn't running (no mic/speaker attached) —
    /// in that case it simply never sends.
    pub orchestrator_status: tokio::sync::broadcast::Sender<orchestrator::State>,
    pub embedder: Arc<rag::SharedEmbeddingEngine>,
    /// In-memory RAG router/retrieval index, rebuilt from SQLite after every
    /// ingestion or deletion (architecture.md §6.3). `RwLock` since reads
    /// (every chat/voice turn) vastly outnumber writes (ingest/delete).
    pub rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    /// Needed to load a fresh `wakeword::WakewordEngine` per browser
    /// `/ws/voice` session (each session runs its own `orchestrator::run_with`
    /// instance, same as the physical hands-free loop).
    pub wakeword_paths: orchestrator::WakewordPaths,
    /// Whether the wake-word models run on the GPU. Defaults to false; see
    /// `db::AppConfig::wakeword_device` for why the GPU is the wrong home for
    /// them on this board.
    pub wakeword_on_gpu: bool,
    /// Exposed via `/api/server-info` so LAN clients loading the page over
    /// plain HTTP (an insecure context, where `navigator.mediaDevices` is
    /// unavailable) can redirect themselves to the HTTPS listener.
    pub tls_port: u16,
    /// Live feed of what the *physical* hands-free loop heard, for the
    /// `/handsfree` page. Broadcast (not mpsc) so several tabs can watch the
    /// one loop at once.
    pub handsfree_transcript: tokio::sync::broadcast::Sender<String>,
    /// Live feed of the physical loop's reply tokens, same rationale.
    pub handsfree_response: tokio::sync::broadcast::Sender<String>,
    pub handsfree: Arc<HandsFreeStatus>,
    /// `config.toml`'s `[models]` section, kept around so `/api/models` can
    /// scan the LLM/embedding model directories for `/config`'s selection
    /// dropdowns without re-reading and re-parsing `config.toml`.
    pub models: ModelSettings,
    /// The physical USB speaker, shared with the physical hands-free loop
    /// (if it's running) — `/ptt` phone-mic sessions enqueue their replies
    /// here too, so "mic on the phone" still means "speaker on the robot".
    /// `None` if no physical speaker was available at startup (e.g. no
    /// hardware attached, a dev machine); `/ptt` reports that to the client
    /// instead of silently doing nothing.
    pub physical_playback: Option<Arc<audio::PlaybackQueue>>,
    /// Background job runner for `scripts/train_wakeword.py`, backing
    /// `/config`'s "Retrain wake-word model" button. See
    /// `crate::wakeword_train`'s module doc comment.
    pub wakeword_trainer: Arc<crate::wakeword_train::WakewordTrainer>,
    /// Latest CPU/GPU/memory/thermal/power snapshot, refreshed once a second
    /// by a background task and served to the `/monitor` page via
    /// `/api/system`. See `crate::system_stats`.
    pub system_monitor: crate::system_stats::SystemMonitor,
    /// Microcontroller link, when `/config`'s MCU mode is on. `None` (the
    /// default) means motion is simply unavailable.
    pub mcu: Option<mcu::McuLink>,
}
