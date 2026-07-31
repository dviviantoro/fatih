//! ASR via whisper.cpp's own `whisper-server` binary over local HTTP.
//!
//! In-process bindings (`whisper-rs`) were tried first per CLAUDE.md, but
//! `whisper-rs-sys` and `llama-cpp-sys-2` each statically link their own
//! private copy of `ggml`, and linking both into one binary fails with
//! duplicate-symbol errors (they're incompatible in-process). This falls
//! back to the documented alternative: "via their server binaries over a
//! local socket if bindings prove unstable." ASR runs once per utterance
//! (not per-token like LLM generation), so the subprocess/HTTP overhead is
//! negligible here.

mod filter;

use std::io::Cursor;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

pub use filter::filter_transcript;

use serde::Deserialize;
use tokio::process::{Child, Command};
use tokio::time::{sleep, Instant};

#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    #[error("failed to spawn whisper-server: {0}")]
    Spawn(String),
    #[error("whisper-server did not become ready in time")]
    NotReady,
    #[error("failed to encode audio: {0}")]
    Encode(String),
    #[error("transcription request failed: {0}")]
    Request(String),
}

/// A transcription result: the raw whisper output (kept for debugging, per
/// `database_schema.md`'s `messages.raw_asr_text`) and the noise-tag-filtered
/// text actually used downstream (`None` if nothing usable remained).
#[derive(Debug, Clone)]
pub struct Transcription {
    pub raw: String,
    pub filtered: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InferenceResponse {
    text: String,
}

pub struct AsrEngine {
    _child: Child,
    base_url: String,
    client: reqwest::Client,
}

impl AsrEngine {
    /// Spawns `whisper-server` with the given model, bound to
    /// `127.0.0.1:port`, configured for multilingual auto-detect, and waits
    /// for it to report ready via `/health`.
    pub async fn load(
        whisper_server_bin: &Path,
        model_path: &Path,
        port: u16,
        use_gpu: bool,
    ) -> Result<Self, AsrError> {
        let mut cmd = Command::new(whisper_server_bin);
        cmd.arg("--model")
            .arg(model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--language")
            .arg("auto")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if !use_gpu {
            cmd.arg("--no-gpu");
        }

        let child = cmd.spawn().map_err(|e| AsrError::Spawn(e.to_string()))?;

        let base_url = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::new();

        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if Instant::now() > deadline {
                return Err(AsrError::NotReady);
            }
            if let Ok(resp) = client.get(format!("{base_url}/health")).send().await {
                if let Ok(body) = resp.text().await {
                    if body.contains("\"ok\"") {
                        break;
                    }
                }
            }
            sleep(Duration::from_millis(500)).await;
        }

        Ok(Self {
            _child: child,
            base_url,
            client,
        })
    }

    /// Transcribes 16kHz mono f32 PCM samples, applying the noise-tag filter
    /// (architecture.md §7) before returning. Language is fixed to
    /// multilingual auto-detect at server startup (see [`Self::load`]).
    pub async fn transcribe(&self, samples: Vec<f32>) -> Result<Transcription, AsrError> {
        let wav_bytes = encode_wav(&samples)?;

        let part = reqwest::multipart::Part::bytes(wav_bytes)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| AsrError::Request(e.to_string()))?;
        let form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("response_format", "json");

        let resp = self
            .client
            .post(format!("{}/inference", self.base_url))
            .multipart(form)
            .send()
            .await
            .map_err(|e| AsrError::Request(e.to_string()))?;

        let body: InferenceResponse = resp
            .json()
            .await
            .map_err(|e| AsrError::Request(e.to_string()))?;

        let filtered = filter::filter_transcript(&body.text);
        Ok(Transcription {
            raw: body.text,
            filtered,
        })
    }
}

fn encode_wav(samples: &[f32]) -> Result<Vec<u8>, AsrError> {
    let mut buf = Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::new(&mut buf, spec).map_err(|e| AsrError::Encode(e.to_string()))?;
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let val = (clamped * 32767.0) as i16;
        writer
            .write_sample(val)
            .map_err(|e| AsrError::Encode(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| AsrError::Encode(e.to_string()))?;
    Ok(buf.into_inner())
}
