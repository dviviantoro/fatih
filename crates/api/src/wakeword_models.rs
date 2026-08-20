//! Discovery and activation of trained wake-word classifier heads, backing
//! `/config`'s "Wake word" dropdown. Complements `wakeword_train`, which
//! only *produces* a new `.onnx` — this module lists what's already been
//! trained (so switching back to an old phrase never needs a retrain) and
//! switches which one `config.toml` points at.
//!
//! Deliberately does NOT hot-swap the running orchestrator's
//! `wakeword::WakewordEngine` — model paths are not hot-reloadable
//! (CLAUDE.md), so "activate" only stages `config.toml` for the next
//! restart. `WakewordModelsList` exposes both `running_filename` (what this
//! process actually loaded at startup) and `staged_filename` (what
//! `config.toml` currently says) so the UI can tell the difference and
//! prompt for a restart when they diverge.

use std::collections::HashMap;
use std::path::Path;

use serde::Serialize;
use utoipa::ToSchema;

use crate::error::ApiError;

const CONFIG_PATH: &str = "config.toml";
const PHRASES_FILE: &str = "phrases.json";
const NON_CLASSIFIER_ASSETS: [&str; 2] = ["melspectrogram.onnx", "embedding_model.onnx"];

/// Human phrase for the two `.onnx` files this repo ships/documents outside
/// the training pipeline (so they show a real label in the dropdown without
/// needing a `phrases.json` entry): `wakeword_v1.onnx` is this deployment's
/// original "fatih" head (CLAUDE.md); `hey_jarvis_v0.1.onnx` is
/// openWakeWord's bundled example model, kept around for pipeline
/// validation (`crates/wakeword/tests/pipeline_validation.rs`).
fn known_bundled_phrase(filename: &str) -> Option<&'static str> {
    match filename {
        "wakeword_v1.onnx" => Some("fatih"),
        "hey_jarvis_v0.1.onnx" => Some("hey jarvis (bundled example)"),
        _ => None,
    }
}

fn load_phrase_map(model_dir: &str) -> HashMap<String, String> {
    let path = Path::new(model_dir).join(PHRASES_FILE);
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Records `filename` -> `phrase` after a successful training job
/// (`wakeword_train`'s `RESULT|OK|...` handler), so the dropdown shows the
/// phrase that was actually trained instead of a raw filename.
pub fn record_trained_model(model_dir: &str, filename: &str, phrase: &str) -> std::io::Result<()> {
    let mut map = load_phrase_map(model_dir);
    map.insert(filename.to_string(), phrase.to_string());
    let path = Path::new(model_dir).join(PHRASES_FILE);
    std::fs::write(path, serde_json::to_string_pretty(&map)?)
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct WakewordModelInfo {
    pub filename: String,
    pub phrase: String,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct WakewordModelsList {
    /// What this running `robot-server` process actually loaded at
    /// startup — the wake word that works right now.
    pub running_filename: String,
    /// What `config.toml` currently points at. Differs from
    /// `running_filename` after "activate" until the next restart.
    pub staged_filename: String,
    pub models: Vec<WakewordModelInfo>,
}

pub fn list_models(model_dir: &str, running_filename: &str) -> Result<WakewordModelsList, ApiError> {
    let phrase_map = load_phrase_map(model_dir);
    let mut models = Vec::new();
    let entries = std::fs::read_dir(model_dir).map_err(|e| ApiError::Internal(e.to_string()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("onnx") {
            continue;
        }
        let Some(filename) = path.file_name().and_then(|f| f.to_str()) else {
            continue;
        };
        if NON_CLASSIFIER_ASSETS.contains(&filename) {
            continue;
        }
        let phrase = phrase_map
            .get(filename)
            .cloned()
            .or_else(|| known_bundled_phrase(filename).map(str::to_string))
            .unwrap_or_else(|| filename.trim_end_matches(".onnx").to_string());
        models.push(WakewordModelInfo {
            filename: filename.to_string(),
            phrase,
        });
    }
    models.sort_by_key(|a| a.phrase.to_lowercase());

    let staged_filename =
        read_staged_classifier_filename().unwrap_or_else(|| running_filename.to_string());

    Ok(WakewordModelsList {
        running_filename: running_filename.to_string(),
        staged_filename,
        models,
    })
}

fn read_staged_classifier_filename() -> Option<String> {
    let text = std::fs::read_to_string(CONFIG_PATH).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("wakeword_classifier_filename") else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix('=') else {
            continue;
        };
        return Some(rest.trim().trim_matches('"').to_string());
    }
    None
}

/// Points `config.toml`'s `wakeword_classifier_filename` at `filename` via a
/// targeted single-line replace — not a full TOML parse+reserialize, which
/// would strip `config.toml`'s comments. Same "treat config.toml as
/// line-oriented text" approach `run.sh` already uses to read it.
pub fn activate_model(model_dir: &str, filename: &str) -> Result<(), ApiError> {
    if !Path::new(model_dir).join(filename).exists() {
        return Err(ApiError::NotFound {
            message: format!("no such wakeword model: {filename}"),
            code: "WAKEWORD_MODEL_NOT_FOUND",
        });
    }
    let text = std::fs::read_to_string(CONFIG_PATH).map_err(|e| ApiError::Internal(e.to_string()))?;
    let mut found = false;
    let new_lines: Vec<String> = text
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("wakeword_classifier_filename") && trimmed.contains('=') {
                found = true;
                format!("wakeword_classifier_filename = \"{filename}\"")
            } else {
                line.to_string()
            }
        })
        .collect();
    if !found {
        return Err(ApiError::Internal(
            "wakeword_classifier_filename not found in config.toml".to_string(),
        ));
    }
    std::fs::write(CONFIG_PATH, new_lines.join("\n") + "\n")
        .map_err(|e| ApiError::Internal(e.to_string()))?;
    Ok(())
}
