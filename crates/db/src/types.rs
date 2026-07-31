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
}

#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
pub struct AppConfigUpdate {
    pub system_prompt: Option<String>,
    pub tts_voice: Option<String>,
    pub idle_timeout_seconds: Option<i64>,
    pub wake_threshold: Option<f64>,
    pub rag_document_similarity_threshold: Option<f64>,
    pub rag_chunk_top_k: Option<i64>,
}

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
