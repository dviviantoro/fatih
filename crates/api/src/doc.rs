use utoipa::OpenApi;

use crate::error::ApiErrorBody;
use crate::routes::{chat, config, conversations, documents, health, voices};

#[derive(OpenApi)]
#[openapi(
    paths(
        documents::list_documents,
        documents::upload_document,
        documents::get_document,
        documents::get_extracted_metadata,
        documents::delete_document,
        chat::send_message,
        conversations::list_messages,
        conversations::get_recent,
        config::get_config,
        config::update_config,
        voices::list_voices,
        voices::preview_voice,
        health::get_health,
        health::get_server_info,
    ),
    components(schemas(
        db::Document,
        db::DocumentStatus,
        db::DocumentChunk,
        db::DocumentChunkEntity,
        db::DocumentDetail,
        db::ExtractedDocumentMetadata,
        db::NerCategories,
        documents::UploadAccepted,
        chat::ChatRequest,
        chat::ChatResponse,
        chat::Source,
        db::Message,
        db::RecentConversation,
        db::MessageRole,
        db::AppConfig,
        db::AppConfigUpdate,
        db::Voice,
        health::Health,
        health::ServerInfo,
        ApiErrorBody,
    )),
    tags((name = "fatih", description = "Fatih voice assistant API"))
)]
pub struct ApiDoc;
