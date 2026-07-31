use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone)]
pub struct AppState {
    pub db: db::Db,
    pub llm: Arc<llm::LlmEngine>,
    pub asr: Arc<asr::AsrEngine>,
    pub tts: Arc<tts::SharedTtsEngine>,
    pub voice_styles: Arc<HashMap<String, Arc<tts::Style>>>,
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
    /// Exposed via `/api/server-info` so LAN clients loading the page over
    /// plain HTTP (an insecure context, where `navigator.mediaDevices` is
    /// unavailable) can redirect themselves to the HTTPS listener.
    pub tls_port: u16,
}
