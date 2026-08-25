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
    // The frontend submits the whole form on every save (not a diff), so
    // this is the full resulting state, not just what changed — still the
    // signal `/config` changes were previously invisible on the terminal at
    // all. Redact the API key: it's the one field here that's a secret, not
    // a setting, and would otherwise land in cleartext in the log.
    let mut loggable = update.clone();
    // Every secret here must be redacted, not just the first one that existed.
    // Adding the Groq key without adding it here printed a live credential in
    // cleartext to the terminal on the very first save.
    if loggable.openrouter_api_key.is_some() {
        loggable.openrouter_api_key = Some("<redacted>".to_string());
    }
    if loggable.groq_api_key.is_some() {
        loggable.groq_api_key = Some("<redacted>".to_string());
    }
    tracing::info!(update = ?loggable, "config updated via /config");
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
    /// KV-cache bytes per token of context, for `.gguf` models only (`None`
    /// for ONNX/whisper entries, and for a GGUF whose header can't be read).
    ///
    /// The Memory tab multiplies this by `llm_n_ctx` — the KV cache is
    /// allocated up front for the whole window, so it is the term that moves
    /// when the context slider does, and it varies more than 10x across the
    /// models in this directory. Without it that slider would look inert.
    pub kv_bytes_per_token: Option<u64>,
    /// The model's own trained context length, so `/config` can flag an
    /// `llm_n_ctx` set above it as allocation the model cannot use.
    pub train_context: Option<u64>,
    /// True for the model `config.toml` points at.
    ///
    /// `/config` used to offer a literal "(default from config.toml)" entry
    /// whose value was the empty string, which meant the dropdown showed the
    /// same file twice — once unnamed, once by name — and picking the wrong
    /// one was indistinguishable. Now every option is a real named model and
    /// this flag just annotates one of them, so what the dropdown displays and
    /// what the robot loads are always the same thing.
    pub is_default: bool,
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
    /// Total bytes of the Supertonic ONNX graphs. Not a dropdown — the voice
    /// is chosen by *style*, and the graphs themselves are fixed — but the
    /// Memory tab still has to account for them, since they are loaded first
    /// and take their share of the same pool everything else competes for.
    pub tts_bytes: u64,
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
            // Compared by filename rather than by the whole path: the entry
            // path is built from `read_dir` while `reference_path` comes from
            // `config.toml` verbatim, so the two spell the same file
            // differently ("models/asr/base.bin" vs "./models/asr/base.bin")
            // often enough that a string compare on the full path would mark
            // nothing as default. They are siblings in one directory by
            // construction, so the filename alone identifies the file.
            let is_default = std::path::Path::new(reference_path)
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == filename);
            // Only GGUF carries the attention geometry, and only the LLM
            // dropdown lists GGUF — so this reads a few KB of header for the
            // handful of `.gguf` files and does nothing at all for the ONNX
            // and whisper scans.
            let geometry = (extension == "gguf")
                .then(|| crate::gguf::kv_geometry(&path))
                .flatten();
            Some(ModelOption {
                filename,
                path: path.to_string_lossy().into_owned(),
                size_bytes: entry.metadata().map(|m| m.len()).unwrap_or(0),
                kv_bytes_per_token: geometry.map(|g| g.bytes_per_token),
                train_context: geometry.map(|g| g.train_context).filter(|c| *c > 0),
                is_default,
            })
        })
        .collect();
    out.sort_by(|a, b| a.filename.cmp(&b.filename));
    out
}

/// Total bytes of every `.onnx` graph under the TTS model directory.
///
/// Descends one level, because `config.toml`'s `tts_model_dir` names the
/// *bundle* (`models/tts`) while the four graphs live in its `onnx/`
/// subdirectory next to the voice styles — a flat scan of the configured path
/// finds nothing and would silently report TTS as costing zero.
///
/// Best-effort: a missing or unreadable directory reports 0 rather than
/// failing the whole `/api/models` call, since the Memory tab degrades to
/// "TTS unaccounted for" far more gracefully than to "no models listed".
fn directory_onnx_bytes(dir: &str) -> u64 {
    fn onnx_bytes_in(dir: &std::path::Path) -> u64 {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("onnx"))
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum()
    }

    let root = std::path::Path::new(dir);
    let mut total = onnx_bytes_in(root);
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                total += onnx_bytes_in(&entry.path());
            }
        }
    }
    total
}

#[utoipa::path(
    get,
    path = "/api/models",
    tag = "config",
    responses((status = 200, description = "OK", body = AvailableModels))
)]
pub async fn list_models(State(state): State<AppState>) -> Result<Json<AvailableModels>, ApiError> {
    // All of this is synchronous filesystem work — several `read_dir`s plus a
    // header read per GGUF — so it belongs off the async executor. Small, but
    // `/config` fetches it on every page load, and a blocked worker thread
    // stalls unrelated requests (including the voice WebSocket) for its
    // duration.
    let models = state.models.clone();
    tokio::task::spawn_blocking(move || AvailableModels {
        llm: scan_sibling_files(&models.llm_gguf_path, "gguf"),
        embedding: scan_sibling_files(&models.embedding_model_path, "onnx"),
        asr: scan_sibling_files(&models.whisper_model_path, "bin"),
        tts_bytes: directory_onnx_bytes(&models.tts_model_dir),
    })
    .await
    .map(Json)
    .map_err(|e| ApiError::Internal(e.to_string()))
}
