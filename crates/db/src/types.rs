use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DocumentStatus {
    Pending,
    Processing,
    Ready,
    Failed,
}

impl DocumentStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub status: DocumentStatus,
    pub summary: Option<String>,
    pub topics: Vec<String>,
    pub chunk_count: i64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct DocumentChunkEntity {
    pub text: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DocumentChunk {
    pub id: String,
    pub chunk_index: i64,
    pub text: String,
    pub summary: String,
    pub topics: Vec<String>,
    pub entities: Vec<DocumentChunkEntity>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DocumentDetail {
    pub id: String,
    pub title: String,
    pub status: DocumentStatus,
    pub summary: Option<String>,
    pub topics: Vec<String>,
    pub chunk_count: i64,
    pub created_at: String,
    pub chunks: Vec<DocumentChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AppConfig {
    pub system_prompt: String,
    pub tts_voice: String,
    pub idle_timeout_seconds: i64,
    pub wake_threshold: f64,
    pub rag_document_similarity_threshold: f64,
    pub rag_chunk_top_k: i64,
    /// Playback gain applied to everything sent to the speaker (1.0 =
    /// unchanged, 0.0 = mute). Read fresh on every wake, same as
    /// `tts_voice` (see `orchestrator::play_ack`'s hot-reload note).
    pub speaker_volume: f64,
    /// Absolute path to a `.gguf` file to load instead of `config.toml`'s
    /// `[models] llm_gguf_path`. Empty = use the config.toml default. Model
    /// paths are explicitly NOT hot-reloadable (CLAUDE.md) — this takes
    /// effect on the next `fatih-server` restart.
    pub llm_model_path: String,
    /// Same as `llm_model_path`, for the RAG embedding `.onnx` model.
    pub embedding_model_path: String,
    /// System prompt used for per-chunk NER/topic/summary extraction during
    /// document ingestion. Must keep asking for the same JSON schema
    /// (`entities`/`topics`/`keywords`/`summary`) or extraction will
    /// silently fall back to empty metadata for every chunk. Defaults to
    /// [`DEFAULT_EXTRACTION_PROMPT`].
    pub extraction_prompt: String,
    /// `webrtc-vad` aggressiveness mode used for wake-phrase and
    /// question-listening speech detection: one of `"quality"` (least
    /// aggressive/most sensitive — the default, best for a mic that isn't
    /// right next to your mouth), `"low_bitrate"`, `"aggressive"`, or
    /// `"very_aggressive"` (most aggressive/least sensitive — requires loud,
    /// close-talking speech, but rejects room noise hardest). Read fresh on
    /// every wake, same as `speaker_volume`.
    pub vad_mode: String,
    /// What Fatih says the instant it wakes, before it has heard the
    /// question. Synthesized once per voice and cached (see
    /// `orchestrator::play_ack`), so changing this takes effect on the next
    /// wake, not immediately.
    pub ack_phrase: String,
    /// Comma-separated list of words the ASR transcript should be
    /// fuzzy-snapped to, for vocabulary the robot hears often but whisper
    /// keeps misspelling (e.g. "Tazakka" catching "tajaka"/"tazaja"/...).
    /// Empty = no correction applied. Read fresh on every transcription.
    pub vocabulary_hints: String,
}

#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
pub struct AppConfigUpdate {
    pub system_prompt: Option<String>,
    pub tts_voice: Option<String>,
    pub idle_timeout_seconds: Option<i64>,
    pub wake_threshold: Option<f64>,
    pub rag_document_similarity_threshold: Option<f64>,
    pub rag_chunk_top_k: Option<i64>,
    pub speaker_volume: Option<f64>,
    pub llm_model_path: Option<String>,
    pub embedding_model_path: Option<String>,
    pub extraction_prompt: Option<String>,
    pub vad_mode: Option<String>,
    pub ack_phrase: Option<String>,
    pub vocabulary_hints: Option<String>,
}

/// Built-in per-chunk extraction prompt, used whenever `app_config`'s
/// `extraction_prompt` is unset or blank. Kept here (not in `rag`, which
/// depends on `db`) so `db::get_config` can fall back to it without a
/// circular crate dependency; `rag::ingest` re-exports it as `CHUNK_PROMPT`.
///
/// Entity labels are a fixed, standard NER taxonomy (not open-ended) so
/// `db::get_extracted_metadata` can group them into `GET
/// /api/documents/{id}/extracted`'s fixed `ner: {PERSON, ORG, GPE, DATE,
/// MONEY}` shape without a lossy free-text-label mapping step.
pub const DEFAULT_EXTRACTION_PROMPT: &str = "You are a document analysis assistant. Given a chunk of text, \
respond with ONLY a single JSON object (no markdown fences, no commentary) matching exactly \
this schema: {\"entities\": [{\"text\": string, \"label\": string}], \"topics\": [string, string], \
\"keywords\": [string, string, string], \"summary\": string}. \"entities\" are named entities \
mentioned in the text; \"label\" MUST be exactly one of: PERSON (named individuals), ORG \
(organizations/institutions/companies), GPE (countries/cities/geopolitical locations), DATE \
(date/time references), MONEY (currency amounts) — omit any entity that doesn't clearly fit one \
of these five categories. \"topics\" is 2-3 short high-level theme tags. \"keywords\" is 3-6 \
specific key terms or short phrases from the text (more granular than topics). \"summary\" is \
1-2 sentences. If the text contains none of something, use an empty list.";

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Voice {
    pub id: String,
    pub display_name: String,
    pub language: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    User,
    Assistant,
    System,
}

impl MessageRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::System => "system",
        }
    }
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Message {
    pub id: String,
    pub role: MessageRole,
    pub text: String,
    pub used_rag: bool,
    pub created_at: String,
}

/// A document-level summary + embedding, for building the in-memory RAG
/// router index at startup (`architecture.md` §6.3).
#[derive(Debug, Clone)]
pub struct EmbeddedDocumentSummary {
    pub id: String,
    pub title: String,
    pub summary: String,
    pub embedding: Vec<f32>,
}

/// A chunk + embedding, for building the in-memory RAG retrieval index.
#[derive(Debug, Clone)]
pub struct EmbeddedChunk {
    pub id: String,
    pub document_id: String,
    pub text: String,
    pub embedding: Vec<f32>,
}

/// The most recently active conversation's last few turns, for the `/`
/// dashboard's "recent conversation summary" (ui_architecture.md §2.1).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct RecentConversation {
    pub conversation_id: String,
    pub channel: String,
    pub messages: Vec<Message>,
}

/// Named-entity groups using a fixed, standard taxonomy — deliberately a
/// closed set of fields (not a generic map) to match a specific downstream
/// consumer's expected JSON shape for `GET /api/documents/{id}/extracted`.
#[derive(Debug, Clone, Default, Serialize, ToSchema)]
pub struct NerCategories {
    #[serde(rename = "PERSON")]
    pub person: Vec<String>,
    #[serde(rename = "ORG")]
    pub org: Vec<String>,
    #[serde(rename = "GPE")]
    pub gpe: Vec<String>,
    #[serde(rename = "DATE")]
    pub date: Vec<String>,
    #[serde(rename = "MONEY")]
    pub money: Vec<String>,
}

/// Document-level "extracted metadata" view, aggregated from the document
/// row + all its chunks' entities. A distinct shape from [`DocumentDetail`]
/// (which is our internal, chunk-by-chunk representation) — this one exists
/// specifically to match an external consumer's expected schema.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ExtractedDocumentMetadata {
    pub hash: String,
    pub filename: String,
    pub location: String,
    pub keywords: Vec<String>,
    pub language: String,
    pub ner: NerCategories,
    pub topics: Vec<String>,
}
