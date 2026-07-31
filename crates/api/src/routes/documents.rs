use std::path::Path as StdPath;
use std::sync::Arc;

use axum::extract::{Multipart, Path, State};
use axum::http::StatusCode;
use axum::Json;
use db::{Document, DocumentDetail, DocumentStatus, ExtractedDocumentMetadata};
use serde::Serialize;
use sha2::{Digest, Sha256};
use utoipa::ToSchema;

use crate::error::ApiError;
use crate::state::AppState;

const UPLOAD_DIR: &str = "data/uploads";

/// Keeps only ASCII alphanumerics, `.`, `_`, `-` from the original filename
/// so it's safe to use as a path segment on disk (no `/`, `..`, etc.).
fn sanitize_filename(filename: &str) -> String {
    let cleaned: String = filename
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "upload".to_string()
    } else {
        cleaned
    }
}

#[derive(Debug, Serialize, ToSchema)]
pub struct UploadAccepted {
    pub id: String,
    pub status: DocumentStatus,
}

const SUPPORTED_EXTENSIONS: [&str; 3] = ["pdf", "txt", "md"];

#[utoipa::path(
    get,
    path = "/api/documents",
    tag = "documents",
    responses((status = 200, description = "OK", body = [Document]))
)]
pub async fn list_documents(
    State(state): State<AppState>,
) -> Result<Json<Vec<Document>>, ApiError> {
    Ok(Json(state.db.list_documents().await?))
}

#[utoipa::path(
    post,
    path = "/api/documents",
    tag = "documents",
    responses(
        (status = 202, description = "Accepted, ingestion started", body = UploadAccepted),
        (status = 400, description = "Missing file field"),
        (status = 415, description = "Unsupported file type")
    )
)]
pub async fn upload_document(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<UploadAccepted>), ApiError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = "upload".to_string();
    let mut content_type = "application/octet-stream".to_string();

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::BadRequest(e.to_string()))?
    {
        if field.name() == Some("file") {
            filename = field.file_name().unwrap_or("upload").to_string();
            content_type = field
                .content_type()
                .unwrap_or("application/octet-stream")
                .to_string();
            let data = field
                .bytes()
                .await
                .map_err(|e| ApiError::BadRequest(e.to_string()))?;
            file_bytes = Some(data.to_vec());
        }
    }

    let bytes = file_bytes.ok_or_else(|| ApiError::BadRequest("missing 'file' field".to_string()))?;

    let ext = StdPath::new(&filename)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_lowercase();
    if !SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
        return Err(ApiError::UnsupportedMediaType(format!(
            "unsupported file type '{ext}' (supported: {SUPPORTED_EXTENSIONS:?})"
        )));
    }

    let hash_hex = format!("{:x}", Sha256::digest(filename.as_bytes()));
    let stored_filename = format!("{}_{}", uuid::Uuid::new_v4(), sanitize_filename(&filename));
    tokio::fs::create_dir_all(UPLOAD_DIR)
        .await
        .map_err(|e| ApiError::Internal(e.to_string()))?;
    let storage_path = format!("{UPLOAD_DIR}/{stored_filename}");
    tokio::fs::write(&storage_path, &bytes)
        .await
        .map_err(|e| ApiError::Internal(e.to_string()))?;

    let document_id = state
        .db
        .create_document(&filename, &filename, &content_type, &hash_hex, &storage_path)
        .await?;

    // Ingestion runs in the background; the response returns immediately
    // per api_endpoint.md §3.1 ("kicks off async ingestion job, returns
    // immediately"). The UI polls GET /api/documents for status.
    let db = state.db.clone();
    let llm = Arc::clone(&state.llm);
    let embedder = Arc::clone(&state.embedder);
    let rag_index = Arc::clone(&state.rag_index);
    let doc_id = document_id.clone();
    tokio::spawn(async move {
        let result =
            rag::ingest_document(&db, &llm, &embedder, &doc_id, &filename, &content_type, &bytes)
                .await;
        if result.is_ok() {
            match rag::load_index(&db).await {
                Ok(new_index) => {
                    *rag_index.write().await = new_index;
                    tracing::info!(document_id = %doc_id, "rag index refreshed after ingestion");
                }
                Err(e) => {
                    tracing::error!(error = %e, "failed to refresh rag index after ingestion");
                }
            }
        }
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(UploadAccepted {
            id: document_id,
            status: DocumentStatus::Pending,
        }),
    ))
}

#[utoipa::path(
    get,
    path = "/api/documents/{id}",
    tag = "documents",
    params(("id" = String, Path, description = "Document id")),
    responses(
        (status = 200, description = "OK", body = DocumentDetail),
        (status = 404, description = "Not found")
    )
)]
pub async fn get_document(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<DocumentDetail>, ApiError> {
    state
        .db
        .get_document(&id)
        .await?
        .map(Json)
        .ok_or_else(|| ApiError::NotFound {
            message: format!("document {id} not found"),
            code: "DOCUMENT_NOT_FOUND",
        })
}

#[utoipa::path(
    get,
    path = "/api/documents/{id}/extracted",
    tag = "documents",
    params(("id" = String, Path, description = "Document id")),
    responses(
        (status = 200, description = "OK", body = ExtractedDocumentMetadata),
        (status = 404, description = "Not found")
    )
)]
pub async fn get_extracted_metadata(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<ExtractedDocumentMetadata>, ApiError> {
    state
        .db
        .get_extracted_metadata(&id)
        .await?
        .map(Json)
        .ok_or_else(|| ApiError::NotFound {
            message: format!("document {id} not found"),
            code: "DOCUMENT_NOT_FOUND",
        })
}

#[utoipa::path(
    delete,
    path = "/api/documents/{id}",
    tag = "documents",
    params(("id" = String, Path, description = "Document id")),
    responses(
        (status = 204, description = "No content"),
        (status = 404, description = "Not found")
    )
)]
pub async fn delete_document(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    if state.db.delete_document(&id).await? {
        match rag::load_index(&state.db).await {
            Ok(new_index) => *state.rag_index.write().await = new_index,
            Err(e) => tracing::error!(error = %e, "failed to refresh rag index after delete"),
        }
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound {
            message: format!("document {id} not found"),
            code: "DOCUMENT_NOT_FOUND",
        })
    }
}
