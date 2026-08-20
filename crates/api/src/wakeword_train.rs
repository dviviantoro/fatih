//! Background job runner for `scripts/train_wakeword.py`, the offline
//! custom openWakeWord classifier trainer (CLAUDE.md's Python exception —
//! one-time, dev-time, never a runtime dependency). Mirrors the existing
//! "kick off async work, return immediately, let the UI poll" pattern
//! already used for document ingestion (`routes::documents::upload_document`
//! / `rag::ingest_document`), since this is the same shape of problem: a
//! job that takes real wall-clock time and shouldn't block the HTTP
//! response or the rest of the server.
//!
//! Deliberately does NOT hot-swap the running orchestrator's
//! `wakeword::WakewordEngine` or edit `config.toml` — model paths are not
//! hot-reloadable (CLAUDE.md), so the produced `.onnx` file just sits on
//! disk until a human points `wakeword_classifier_filename` at it and
//! restarts `robot-server`, same as changing any other model path.

use std::process::Stdio;
use std::sync::Arc;

use serde::Serialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::RwLock;
use utoipa::ToSchema;

const PYTHON_BIN: &str = "scripts/.venv/bin/python";
const TRAIN_SCRIPT: &str = "scripts/train_wakeword.py";

#[derive(Debug, Clone, Copy, Serialize, ToSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainingState {
    Idle,
    Running,
    Succeeded,
    Failed,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct WakewordTrainingStatus {
    pub state: TrainingState,
    pub phrase: Option<String>,
    /// Current pipeline stage (`synth_positive`, `synth_negative`,
    /// `extract_features`, `training`, `exporting`, `validating`) — see
    /// `scripts/train_wakeword.py`'s module doc comment for the full list.
    pub stage: Option<String>,
    pub pct: u8,
    pub message: Option<String>,
    /// Set once `state` is `succeeded` — where the new `.onnx` was written,
    /// relative to the repo root.
    pub output_path: Option<String>,
    pub error: Option<String>,
}

impl Default for WakewordTrainingStatus {
    fn default() -> Self {
        Self {
            state: TrainingState::Idle,
            phrase: None,
            stage: None,
            pct: 0,
            message: None,
            output_path: None,
            error: None,
        }
    }
}

pub struct WakewordTrainer {
    status: RwLock<WakewordTrainingStatus>,
}

fn sanitize_phrase_for_filename(phrase: &str) -> String {
    let cleaned: String = phrase
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if cleaned.is_empty() {
        "custom".to_string()
    } else {
        cleaned
    }
}

impl WakewordTrainer {
    pub fn new() -> Self {
        Self {
            status: RwLock::new(WakewordTrainingStatus::default()),
        }
    }

    pub async fn status(&self) -> WakewordTrainingStatus {
        self.status.read().await.clone()
    }

    /// Starts a retrain job for `phrase` in the background. Returns `false`
    /// without starting anything if a job is already running — callers
    /// surface that as 409 Conflict, not a silent no-op.
    pub async fn start(self: &Arc<Self>, phrase: String) -> bool {
        {
            let mut status = self.status.write().await;
            if status.state == TrainingState::Running {
                return false;
            }
            *status = WakewordTrainingStatus {
                state: TrainingState::Running,
                phrase: Some(phrase.clone()),
                stage: Some("starting".to_string()),
                pct: 0,
                message: Some("launching training script".to_string()),
                output_path: None,
                error: None,
            };
        }

        let this = Arc::clone(self);
        tokio::spawn(async move {
            this.run(phrase).await;
        });
        true
    }

    async fn set_failed(&self, msg: String) {
        let mut s = self.status.write().await;
        s.state = TrainingState::Failed;
        s.error = Some(msg);
    }

    async fn run(&self, phrase: String) {
        let output_path = format!(
            "models/wakeword/wakeword_{}.onnx",
            sanitize_phrase_for_filename(&phrase)
        );

        let mut child = match Command::new(PYTHON_BIN)
            .arg(TRAIN_SCRIPT)
            .arg(&phrase)
            .arg("--output")
            .arg(&output_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                self.set_failed(format!(
                    "failed to launch {PYTHON_BIN} {TRAIN_SCRIPT}: {e} \
                     (has `scripts/.venv` been created? see scripts/train_wakeword.py)"
                ))
                .await;
                return;
            }
        };

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        if let Some(stderr) = stderr {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(line, "wakeword training stderr");
                }
            });
        }

        if let Some(stdout) = stdout {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                self.handle_line(&line).await;
            }
        }

        match child.wait().await {
            Ok(status) => {
                let mut s = self.status.write().await;
                // A script that exits without ever printing a RESULT|...
                // line (crash, kill -9, etc.) must not leave the UI stuck
                // showing "running" forever.
                if s.state == TrainingState::Running {
                    s.state = TrainingState::Failed;
                    s.error = Some(format!(
                        "training script exited ({status}) without reporting a result"
                    ));
                }
            }
            Err(e) => {
                self.set_failed(format!("failed to wait on training process: {e}"))
                    .await;
            }
        }
    }

    async fn handle_line(&self, line: &str) {
        let mut parts = line.splitn(4, '|');
        match (parts.next(), parts.next(), parts.next(), parts.next()) {
            (Some("PROGRESS"), Some(stage), Some(pct), Some(msg)) => {
                let mut s = self.status.write().await;
                s.stage = Some(stage.to_string());
                if let Ok(pct) = pct.parse() {
                    s.pct = pct;
                }
                s.message = Some(msg.to_string());
            }
            (Some("RESULT"), Some("OK"), Some(path), _) => {
                let mut s = self.status.write().await;
                s.state = TrainingState::Succeeded;
                s.pct = 100;
                s.output_path = Some(path.to_string());
                s.message = Some("training complete".to_string());
                if let (Some(phrase), Some(filename)) = (
                    s.phrase.clone(),
                    std::path::Path::new(path)
                        .file_name()
                        .and_then(|f| f.to_str()),
                ) {
                    if let Some(model_dir) = std::path::Path::new(path)
                        .parent()
                        .and_then(|p| p.to_str())
                    {
                        if let Err(e) =
                            crate::wakeword_models::record_trained_model(model_dir, filename, &phrase)
                        {
                            tracing::warn!(error = %e, "failed to record trained wakeword model phrase");
                        }
                    }
                }
            }
            (Some("RESULT"), Some("ERROR"), Some(msg), _) => {
                let mut s = self.status.write().await;
                s.state = TrainingState::Failed;
                s.error = Some(msg.to_string());
            }
            _ => {
                tracing::debug!(line, "wakeword training: unrecognized stdout line");
            }
        }
    }
}
