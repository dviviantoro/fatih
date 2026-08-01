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
mod vocabulary;

use std::io::Cursor;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

pub use filter::filter_transcript;
pub use vocabulary::correct_vocabulary;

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
    /// Only present with `response_format=verbose_json`: the full language
    /// name whisper actually decoded with (e.g. "english", "indonesian"),
    /// per `whisper_lang_str_full`. Absent defensively rather than failing
    /// the whole request if whisper-server's output format ever changes.
    #[serde(default)]
    language: Option<String>,
}

/// The only languages Fatih is meant to understand, per whisper.cpp's
/// `whisper_lang_str_full` naming (lowercase full names, not ISO codes).
/// Anything whisper decodes as something else — which in practice means it
/// mis-detected room noise/silence/echo as some other language entirely,
/// e.g. Spanish or Korean — is treated as unusable rather than passed
/// downstream as a "transcript".
const ALLOWED_LANGUAGES: &[&str] = &["indonesian", "english", "arabic"];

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

        // `kill_on_drop` only fires if this process unwinds normally and the
        // `Child` is actually dropped — it does nothing when we're SIGKILLed,
        // OOM-killed, or panic in a way that skips the drop. whisper-server
        // holds ~1 GB, so an orphan left behind that way is enough to make
        // the *next* run fail with a CUDA OOM on this 7.5 GB unified-memory
        // board (which is exactly what happened). PR_SET_PDEATHSIG asks the
        // kernel to SIGKILL the child the moment its parent dies, whatever
        // the cause, so orphans become impossible rather than merely
        // unlikely.
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(|| {
                // Safe in a post-fork/pre-exec context: prctl is
                // async-signal-safe and touches only this process.
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Guard the race where the parent died between fork and
                // prctl: getppid() == 1 means we were already re-parented to
                // init, so the death signal will never arrive.
                if libc::getppid() == 1 {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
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
    /// (architecture.md §7) and the [`ALLOWED_LANGUAGES`] filter before
    /// returning. Language is fixed to multilingual auto-detect at server
    /// startup (see [`Self::load`]) — whisper still auto-picks a language
    /// per utterance from among everything it knows, so we ask for
    /// `verbose_json` to see which one it picked and reject the whole
    /// utterance if it's not one of ours.
    ///
    /// `vocabulary_hints` is `AppConfig.vocabulary_hints` (comma-separated
    /// canonical spellings) — the filtered text has each word fuzzy-snapped
    /// to the nearest hint, catching whisper's unstable spelling of names
    /// it rarely hears (e.g. "Tazakka" coming back as "tajaka"/"tazaja").
    pub async fn transcribe(
        &self,
        samples: Vec<f32>,
        vocabulary_hints: &str,
    ) -> Result<Transcription, AsrError> {
        let wav_bytes = encode_wav(&samples)?;

        let part = reqwest::multipart::Part::bytes(wav_bytes)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| AsrError::Request(e.to_string()))?;
        let form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("response_format", "verbose_json")
            // We only need the `language` field, not the full per-language
            // probability breakdown — skip computing it.
            .text("no_language_probabilities", "true");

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

        let language_allowed = body
            .language
            .as_deref()
            .is_none_or(|lang| ALLOWED_LANGUAGES.contains(&lang.to_lowercase().as_str()));

        let filtered = if language_allowed {
            filter::filter_transcript(&body.text)
                .map(|text| vocabulary::correct_vocabulary(&text, vocabulary_hints))
        } else {
            tracing::debug!(
                text = %body.text,
                language = ?body.language,
                "dropped transcript in unsupported language"
            );
            None
        };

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
