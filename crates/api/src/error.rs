use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use utoipa::ToSchema;

#[derive(Debug, Serialize, ToSchema)]
pub struct ApiErrorBody {
    pub error: String,
    pub code: String,
}

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{message}")]
    NotFound { message: String, code: &'static str },
    #[error("{0}")]
    UnsupportedMediaType(String),
    /// The request body exceeded the route's configured limit. Distinct from
    /// `BadRequest` because the multipart extractor reports an over-limit body
    /// as an opaque "Error parsing `multipart/form-data` request", which tells
    /// the user nothing about the actual problem.
    #[error("{0}")]
    PayloadTooLarge(String),
    #[error("{0}")]
    Internal(String),
    /// An upstream service this server depends on failed or was unreachable
    /// — currently only OpenRouter. Distinct from `Internal` so the client
    /// can tell "the robot is broken" from "the thing the robot called is".
    #[error("{0}")]
    BadGateway(String),
    #[error(transparent)]
    Db(#[from] db::DbError),
    #[error(transparent)]
    Llm(#[from] llm::LlmError),
    #[error(transparent)]
    Tts(#[from] tts::TtsError),
    #[error(transparent)]
    Rag(#[from] rag::RagError),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, code) = match &self {
            ApiError::BadRequest(_) => (StatusCode::BAD_REQUEST, "BAD_REQUEST".to_string()),
            ApiError::NotFound { code, .. } => (StatusCode::NOT_FOUND, code.to_string()),
            ApiError::UnsupportedMediaType(_) => (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "UNSUPPORTED_MEDIA_TYPE".to_string(),
            ),
            ApiError::PayloadTooLarge(_) => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "PAYLOAD_TOO_LARGE".to_string(),
            ),
            ApiError::Internal(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL_ERROR".to_string(),
            ),
            ApiError::BadGateway(_) => (StatusCode::BAD_GATEWAY, "BAD_GATEWAY".to_string()),
            ApiError::Db(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL_ERROR".to_string(),
            ),
            ApiError::Llm(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "LLM_ERROR".to_string(),
            ),
            ApiError::Tts(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "TTS_ERROR".to_string(),
            ),
            ApiError::Rag(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "RAG_ERROR".to_string(),
            ),
        };
        let body = ApiErrorBody {
            error: self.to_string(),
            code,
        };
        (status, Json(body)).into_response()
    }
}
