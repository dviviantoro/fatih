use axum::extract::State;
use axum::Json;
use db::{AppConfig, AppConfigUpdate};
use serde::Serialize;
use utoipa::ToSchema;

use crate::error::ApiError;
use crate::state::AppState;

#[utoipa::path(
    get,
    path = "/api/config",
    tag = "config",
    responses((status = 200, description = "OK", body = AppConfig))
)]
pub async fn get_config(State(state): State<AppState>) -> Result<Json<AppConfig>, ApiError> {
    Ok(Json(state.db.get_config().await?))
}

#[utoipa::path(
    put,
    path = "/api/config",
    tag = "config",
    request_body = AppConfigUpdate,
    responses((status = 200, description = "OK, returns full updated config", body = AppConfig))
)]
pub async fn update_config(
    State(state): State<AppState>,
    Json(update): Json<AppConfigUpdate>,
) -> Result<Json<AppConfig>, ApiError> {
    Ok(Json(state.db.update_config(update).await?))
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ModelOption {
    pub filename: String,
    /// Absolute-ish path (as configured), suitable to save straight into
    /// `AppConfig.llm_model_path` / `embedding_model_path` / `asr_model_path`.
    pub path: String,
    /// File size in bytes. Surfaced so `/config` can show what a switch costs
    /// in RAM before you restart into it — on this board that is the whole
    /// question (see `RESOURCE.md`).
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct AvailableModels {
    /// `.gguf` files found alongside `config.toml`'s configured LLM model.
    pub llm: Vec<ModelOption>,
    /// `.onnx` files found alongside `config.toml`'s configured embedding model.
    pub embedding: Vec<ModelOption>,
    /// `.bin` files found alongside `config.toml`'s configured whisper.cpp
    /// ASR model — e.g. `small.bin` vs `large-v3-turbo-q5_0.bin`.
    pub asr: Vec<ModelOption>,
}

/// Lists files with `extension` in the same directory as `reference_path`
/// (a full file path from `config.toml`), so `/config`'s model dropdowns
/// show real choices without needing a separate "models directory" setting.
fn scan_sibling_files(reference_path: &str, extension: &str) -> Vec<ModelOption> {
    let dir = std::path::Path::new(reference_path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<ModelOption> = entries
        .flatten()
        .filter(|entry| {
            entry.path().extension().and_then(|e| e.to_str()) == Some(extension)
        })
        .filter_map(|entry| {
            let path = entry.path();
            let filename = path.file_name()?.to_str()?.to_string();
            Some(ModelOption {
                filename,
                path: path.to_string_lossy().into_owned(),
                size_bytes: entry.metadata().map(|m| m.len()).unwrap_or(0),
            })
        })
        .collect();
    out.sort_by(|a, b| a.filename.cmp(&b.filename));
    out
}

#[utoipa::path(
    get,
    path = "/api/models",
    tag = "config",
    responses((status = 200, description = "OK", body = AvailableModels))
)]
pub async fn list_models(State(state): State<AppState>) -> Result<Json<AvailableModels>, ApiError> {
    Ok(Json(AvailableModels {
        llm: scan_sibling_files(&state.models.llm_gguf_path, "gguf"),
        embedding: scan_sibling_files(&state.models.embedding_model_path, "onnx"),
        asr: scan_sibling_files(&state.models.whisper_model_path, "bin"),
    }))
}
