use std::path::Path as StdPath;
use std::sync::Arc;

use axum::extract::{Multipart, Path, State};
use axum::response::IntoResponse;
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

/// Largest document accepted by `POST /api/documents`.
///
/// axum's own default is **2MB**, which is far too small for the PDFs this
/// knowledge base exists to hold — and an over-limit body surfaces through the
/// `Multipart` extractor as the useless message "Error parsing
/// `multipart/form-data` request", giving no hint that size was the problem.
/// The route therefore raises the limit (see `DefaultBodyLimit` where it is
/// registered in `main.rs`) and checks `Content-Length` itself to produce a
/// real 413 with a real explanation.
///
/// 32MB is a deliberate ceiling, not a shrug: the field is buffered fully in
/// memory here, and this board shares 7.4GB across every loaded model.
pub const MAX_UPLOAD_BYTES: usize = 32 * 1024 * 1024;

#[utoipa::path(
    post,
    path = "/api/documents",
    tag = "documents",
    responses(
        (status = 202, description = "Accepted, ingestion started", body = UploadAccepted),
        (status = 400, description = "Missing file field"),
        (status = 413, description = "File larger than MAX_UPLOAD_BYTES"),
        (status = 415, description = "Unsupported file type")
    )
)]
pub async fn upload_document(
    State(state): State<AppState>,
    // Runs before `Multipart` (extractors execute left to right), so an
    // oversized upload is rejected with an accurate error instead of failing
    // opaquely once the body-limit layer cuts the stream off mid-parse.
    headers: axum::http::HeaderMap,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<UploadAccepted>), ApiError> {
    if let Some(len) = headers
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
    {
        if len > MAX_UPLOAD_BYTES {
            return Err(ApiError::PayloadTooLarge(format!(
                "file is {:.1} MB, which is over the {} MB limit",
                len as f64 / (1024.0 * 1024.0),
                MAX_UPLOAD_BYTES / (1024 * 1024)
            )));
        }
    }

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

    let hash_hex = format!("{:x}", Sha256::digest(&bytes));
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
            // Terms outlive the chunks that introduced them unless pruned,
            // and a stale term keeps steering questions toward content that
            // no longer exists. Done here so it happens on exactly the events
            // that already rebuild the vector index.
            if let Ok(removed) = db.prune_orphan_terms().await {
                if removed > 0 {
                    tracing::info!(removed, "pruned orphan RAG terms");
                }
            }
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

/// Serves the original uploaded file so the Knowledge page can show the real
/// PDF, not just the text pulled out of it.
///
/// `inline` rather than `attachment`: the point is to *read* it in the
/// browser's built-in viewer. The stored path is used verbatim from the
/// database — it was generated by `upload_document` from a UUID plus a
/// sanitized filename, so it is not attacker-controlled, but the path is
/// still checked to stay inside `UPLOAD_DIR` before anything is read.
#[utoipa::path(
    get,
    path = "/api/documents/{id}/file",
    tag = "documents",
    params(("id" = String, Path, description = "Document id")),
    responses(
        (status = 200, description = "The original uploaded file"),
        (status = 404, description = "Document or file not found")
    )
)]
pub async fn get_document_file(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<axum::response::Response, ApiError> {
    let not_found = || ApiError::NotFound {
        message: format!("no stored file for document {id}"),
        code: "DOCUMENT_FILE_NOT_FOUND",
    };
    let (storage_path, mime_type, source_filename) =
        state.db.get_document_file(&id).await?.ok_or_else(not_found)?;
    let storage_path = storage_path.filter(|p| !p.is_empty()).ok_or_else(not_found)?;

    // Defence in depth: even though this path came from our own writer, never
    // read outside the upload directory on the strength of a database value.
    let upload_root = tokio::fs::canonicalize(UPLOAD_DIR)
        .await
        .map_err(|e| ApiError::Internal(e.to_string()))?;
    let resolved = tokio::fs::canonicalize(&storage_path)
        .await
        .map_err(|_| not_found())?;
    if !resolved.starts_with(&upload_root) {
        tracing::warn!(
            document = %id,
            path = %storage_path,
            "stored document path escapes the upload directory; refusing to serve it"
        );
        return Err(not_found());
    }

    let bytes = tokio::fs::read(&resolved).await.map_err(|_| not_found())?;
    let disposition = format!(
        "inline; filename=\"{}\"",
        source_filename.replace(['"', '\\', '\n', '\r'], "_")
    );
    Ok((
        [
            (axum::http::header::CONTENT_TYPE, mime_type),
            (axum::http::header::CONTENT_DISPOSITION, disposition),
        ],
        bytes,
    )
        .into_response())
}

/// Re-runs ingestion for an existing document from the original file already
/// on disk — no re-upload needed.
///
/// Exists because chunk size is now configurable, and changing it only affects
/// documents ingested afterwards: chunk boundaries and their embeddings are
/// baked in at ingest time. Smaller chunks are the main lever on how much text
/// the model reads before it can start answering.
///
/// Cascade-deletes the old `message_sources` rows, which is harmless today —
/// that table is write-only (nothing reads it back; displayed sources come
/// from the live retrieval result). The removed-chunk count is logged rather
/// than hidden.
#[utoipa::path(
    post,
    path = "/api/documents/{id}/reingest",
    tag = "documents",
    params(("id" = String, Path, description = "Document id")),
    responses(
        (status = 202, description = "Accepted, re-ingestion started", body = UploadAccepted),
        (status = 404, description = "Document or its stored file is missing")
    )
)]
pub async fn reingest_document(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<(StatusCode, Json<UploadAccepted>), ApiError> {
    let not_found = || ApiError::NotFound {
        message: format!("no stored file for document {id}"),
        code: "DOCUMENT_FILE_NOT_FOUND",
    };
    let (storage_path, mime_type, source_filename) =
        state.db.get_document_file(&id).await?.ok_or_else(not_found)?;
    let storage_path = storage_path.filter(|p| !p.is_empty()).ok_or_else(not_found)?;
    let bytes = tokio::fs::read(&storage_path).await.map_err(|_| not_found())?;

    let removed = state.db.delete_document_chunks(&id).await?;
    tracing::info!(
        document_id = %id,
        removed_chunks = removed,
        "re-ingesting document; existing chunks and their citations were removed"
    );
    state
        .db
        .set_document_status(&id, DocumentStatus::Pending, None)
        .await?;

    let db = state.db.clone();
    let llm = Arc::clone(&state.llm);
    let embedder = Arc::clone(&state.embedder);
    let rag_index = Arc::clone(&state.rag_index);
    let doc_id = id.clone();
    tokio::spawn(async move {
        let result = rag::ingest_document(
            &db, &llm, &embedder, &doc_id, &source_filename, &mime_type, &bytes,
        )
        .await;
        if result.is_ok() {
            // Terms outlive the chunks that introduced them unless pruned,
            // and a stale term keeps steering questions toward content that
            // no longer exists. Done here so it happens on exactly the events
            // that already rebuild the vector index.
            if let Ok(removed) = db.prune_orphan_terms().await {
                if removed > 0 {
                    tracing::info!(removed, "pruned orphan RAG terms");
                }
            }
            match rag::load_index(&db).await {
                Ok(new_index) => {
                    *rag_index.write().await = new_index;
                    tracing::info!(document_id = %doc_id, "rag index refreshed after re-ingestion");
                }
                Err(e) => tracing::error!(error = %e, "failed to refresh rag index after re-ingestion"),
            }
        }
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(UploadAccepted {
            id,
            status: DocumentStatus::Pending,
        }),
    ))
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
    // Look the file up *before* the row goes — `storage_path` only exists on
    // the row, so deleting first would strand the upload on disk with nothing
    // left pointing at it. Deleting a document used to do exactly that, and
    // the orphans were invisible: nothing lists them and nothing reclaims
    // them, so `data/uploads/` grew forever.
    let stored_file = state
        .db
        .get_document_file(&id)
        .await?
        .and_then(|(path, _, _)| path)
        .filter(|p| !p.is_empty());

    if !state.db.delete_document(&id).await? {
        return Err(ApiError::NotFound {
            message: format!("document {id} not found"),
            code: "DOCUMENT_NOT_FOUND",
        });
    }

    // The row is the source of truth and it is already gone, so a failed
    // unlink must not fail the request — the document *is* deleted as far as
    // the user is concerned. Log it loudly enough to notice a leak.
    if let Some(path) = stored_file {
        match tokio::fs::remove_file(&path).await {
            Ok(()) => tracing::info!(document_id = %id, %path, "removed stored upload"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => tracing::warn!(
                document_id = %id,
                %path,
                error = %e,
                "document deleted but its uploaded file could not be removed; \
                 it is now orphaned in data/uploads/"
            ),
        }
    }

            // Terms outlive the chunks that introduced them unless pruned,
            // and a stale term keeps steering questions toward content that
            // no longer exists. Done here so it happens on exactly the events
            // that already rebuild the vector index.
            if let Ok(removed) = state.db.prune_orphan_terms().await {
                if removed > 0 {
                    tracing::info!(removed, "pruned orphan RAG terms");
                }
            }
    match rag::load_index(&state.db).await {
        Ok(new_index) => *state.rag_index.write().await = new_index,
        Err(e) => tracing::error!(error = %e, "failed to refresh rag index after delete"),
    }
    Ok(StatusCode::NO_CONTENT)
}
