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
pub mod openrouter;
mod vocabulary;

use std::io::Cursor;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

pub use filter::filter_transcript;
pub use openrouter::{OpenRouterAsr, RawTranscript};
pub use vocabulary::correct_vocabulary;

use serde::Deserialize;
use tokio::process::{Child, Command};
use tokio::time::{sleep, Instant};

#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    #[error("failed to spawn whisper-server: {0}")]
    Spawn(String),
    /// Carries whisper-server's own last words. Without them this is an
    /// unactionable "it didn't start" — the subprocess writes the real reason
    /// (missing model file, CUDA out of memory, port already bound) to stderr
    /// and then exits, and startup used to discard all of it.
    #[error("whisper-server did not become ready in time.{0}")]
    NotReady(String),
    #[error("failed to encode audio: {0}")]
    Encode(String),
    #[error("transcription request failed: {0}")]
    Request(String),
    /// A failure from the optional cloud backend. Distinct from
    /// [`Self::Request`] so a network/API problem isn't reported as a local
    /// whisper-server fault.
    #[error("{0}")]
    Cloud(String),
}

/// Which engine transcribes an utterance.
///
/// `Local` is the default and the only one that needs no network. Selecting
/// the cloud backend uploads recorded audio off the device — see
/// [`crate::openrouter`].
#[derive(Debug, Clone)]
pub enum Backend {
    Local,
    OpenRouter { api_key: String, model: String },
}

impl Backend {
    /// Resolves stored `/config` values into a backend, falling back to
    /// `Local` (with a warning) when the cloud backend is selected but not
    /// fully configured — the robot should keep hearing, not go deaf.
    pub fn from_config(kind: &str, api_key: &str, model: &str) -> Self {
        if !kind.eq_ignore_ascii_case("openrouter") {
            return Backend::Local;
        }
        if api_key.trim().is_empty() || model.trim().is_empty() {
            tracing::warn!(
                has_key = !api_key.trim().is_empty(),
                has_model = !model.trim().is_empty(),
                "stt_backend is set to openrouter but the API key or model is missing — \
                 falling back to local whisper. Fix this in /config."
            );
            return Backend::Local;
        }
        Backend::OpenRouter {
            api_key: api_key.to_string(),
            model: model.to_string(),
        }
    }

    pub fn is_cloud(&self) -> bool {
        matches!(self, Backend::OpenRouter { .. })
    }

    /// Short label for logs; never includes the key.
    pub fn label(&self) -> String {
        match self {
            Backend::Local => "local".to_string(),
            Backend::OpenRouter { model, .. } => format!("openrouter:{model}"),
        }
    }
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

/// The only languages the robot is meant to understand, per whisper.cpp's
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
            // whisper-server defaults to `min(4, hardware_concurrency)`, which
            // leaves two of this board's six cores idle during transcription.
            // Startup-only — unlike the decode parameters, it cannot be set
            // per request.
            .arg("--threads")
            .arg(
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .to_string(),
            )
            .stdout(Stdio::null())
            // Captured rather than discarded: whisper-server reports why it
            // failed here and then exits, so throwing this away turns every
            // startup problem into a bare "did not become ready in time".
            // stdout stays null — that is the per-request transcription
            // chatter, which is genuinely noise.
            .stderr(Stdio::piped())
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

        let mut child = cmd.spawn().map_err(|e| AsrError::Spawn(e.to_string()))?;

        // Drain stderr into a bounded tail, so a failure to start can report
        // what whisper-server actually said. Draining also matters on its own:
        // a piped stream nobody reads fills its pipe buffer and blocks the
        // child, which would be a hang rather than an error.
        let stderr_tail: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()));
        if let Some(stderr) = child.stderr.take() {
            let tail = std::sync::Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                use tokio::io::AsyncBufReadExt;
                let mut lines = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "whisper_server", "{line}");
                    if let Ok(mut tail) = tail.lock() {
                        if tail.len() >= 20 {
                            tail.pop_front();
                        }
                        tail.push_back(line);
                    }
                }
            });
        }

        let base_url = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::new();

        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if Instant::now() > deadline {
                let tail = stderr_tail
                    .lock()
                    .map(|t| t.iter().cloned().collect::<Vec<_>>().join("\n"))
                    .unwrap_or_default();
                let detail = if tail.is_empty() {
                    " It produced no output at all — check that the binary and model \
                     path in config.toml exist."
                        .to_string()
                } else {
                    format!(" Its last output was:\n{tail}")
                };
                return Err(AsrError::NotReady(detail));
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

    /// PID of the `whisper-server` subprocess, so the `/monitor` page can
    /// report ASR's memory alongside this process's — on this board they are
    /// the two largest consumers and looking at only one is misleading.
    /// `None` once the child has been reaped.
    pub fn subprocess_pid(&self) -> Option<u32> {
        self._child.id()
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
        // Greedy: this convenience wrapper is used by the dev console binary
        // and the integration test, neither of which has an `AppConfig` to
        // read `asr_temperature` from. The runtime paths all go through
        // `TranscriptionEngine::transcribe`, which does.
        let raw = self.transcribe_raw(samples, 0.0).await?;
        Ok(finish_transcription(raw, vocabulary_hints))
    }

    /// Transcribes without any filtering — the shared post-processing lives
    /// in [`finish_transcription`] so the local and cloud backends can't
    /// drift apart in how they treat noise tags, languages, or vocabulary.
    pub async fn transcribe_raw(
        &self,
        samples: Vec<f32>,
        temperature: f32,
    ) -> Result<RawTranscript, AsrError> {
        let audio_ctx = audio_ctx_for(samples.len());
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
            .text("no_language_probabilities", "true")
            // Shrink the encoder window to roughly the audio we actually
            // sent — see `audio_ctx_for`.
            .text("audio_ctx", audio_ctx.to_string())
            // Cap whisper's temperature-fallback ladder at a single pass.
            // Left at its default (0.2) it retries at 0.0/0.2/…/1.0 whenever
            // the entropy or logprob threshold trips — up to six full decodes,
            // which is an unbounded latency spike mid-conversation. A bad
            // transcript is caught downstream by `filter_transcript` and the
            // `ALLOWED_LANGUAGES` gate; a six-second pause is not recoverable.
            .text("temperature_inc", "0")
            // `/config`'s "Guessing" slider. 0.0 (greedy) is the default and
            // almost always right; raising it is the lever for a model that
            // locks into a repetition loop on hard audio, which is a real
            // failure mode of the larger models here — measured, large-v3-turbo
            // emits the same sentence three times on a 3s clip when its encoder
            // window is truncated. Note this is the *initial* temperature; the
            // fallback ladder above stays off.
            .text("temperature", temperature.clamp(0.0, 1.0).to_string())
            // `response_format=verbose_json` silently switches token
            // timestamps on, which costs a signal-energy pass plus per-token
            // alignment work. Nothing here reads per-word timings.
            .text("token_timestamps", "false");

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

        Ok(RawTranscript {
            text: body.text,
            language: body.language.map(|l| l.to_lowercase()),
        })
    }
}

/// Sample rate everything in this crate assumes (whisper's native input).
const SAMPLE_RATE_HZ: usize = 16_000;

/// Whisper's full encoder context — a 30-second window at 50 frames/second.
const WHISPER_FULL_AUDIO_CTX: usize = 1500;

/// Encoder frames per second of audio.
const AUDIO_CTX_PER_SEC: usize = WHISPER_FULL_AUDIO_CTX / 30;

/// Floor for the shrunken encoder window.
///
/// Deliberately well above what a 2-3 second utterance strictly needs. The
/// encoder's convolutional front-end and the decoder's cross-attention both
/// degrade if this is cut too close, and the failure mode is quietly worse
/// transcription rather than an error — so this trades some of the available
/// speedup for a margin that has not been empirically swept on this board yet.
const MIN_AUDIO_CTX: usize = 512;

/// How much encoder context to ask whisper for, given the clip length.
///
/// Whisper always pads its input to a 30-second window and runs the encoder
/// over the whole thing, so a 3-second utterance pays for 27 seconds of
/// nothing — and encoder self-attention is roughly O(n²) in this dimension.
/// `audio_ctx` truncates that window, and whisper-server accepts it
/// per-request, so it can track the actual clip instead of being fixed at
/// startup.
///
/// Sized at twice the audio's own requirement, floored at [`MIN_AUDIO_CTX`],
/// and never above whisper's real maximum. Set `ROBOT_ASR_AUDIO_CTX` to pin a
/// specific value while sweeping for the accuracy cliff, or to `0` to disable
/// the optimization entirely and restore the full window.
fn audio_ctx_for(sample_count: usize) -> usize {
    if let Some(override_ctx) = std::env::var("ROBOT_ASR_AUDIO_CTX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return if override_ctx == 0 {
            WHISPER_FULL_AUDIO_CTX
        } else {
            override_ctx.min(WHISPER_FULL_AUDIO_CTX)
        };
    }

    let secs = sample_count.div_ceil(SAMPLE_RATE_HZ);
    let needed = secs * AUDIO_CTX_PER_SEC;
    needed
        .saturating_mul(2)
        .clamp(MIN_AUDIO_CTX, WHISPER_FULL_AUDIO_CTX)
}

/// Maps the ISO-639-1 codes cloud providers tend to return onto the full
/// lowercase names whisper.cpp uses, so [`ALLOWED_LANGUAGES`] can gate both
/// backends with one list. Anything already a full name passes through.
fn normalize_language(lang: &str) -> String {
    match lang.trim().to_lowercase().as_str() {
        "en" => "english",
        "id" | "in" => "indonesian",
        "ar" => "arabic",
        other => return other.to_string(),
    }
    .to_string()
}

/// Applies the language gate, noise-tag filter, and vocabulary correction to
/// a raw transcript — shared by every backend so behaviour is identical
/// whichever one produced the text.
pub fn finish_transcription(raw: RawTranscript, vocabulary_hints: &str) -> Transcription {
    let language_allowed = raw
        .language
        .as_deref()
        .map(normalize_language)
        .is_none_or(|lang| ALLOWED_LANGUAGES.contains(&lang.as_str()));

    let filtered = if language_allowed {
        filter::filter_transcript(&raw.text)
            .map(|text| vocabulary::correct_vocabulary(&text, vocabulary_hints))
    } else {
        tracing::debug!(
            text = %raw.text,
            language = ?raw.language,
            "dropped transcript in unsupported language"
        );
        None
    };

    Transcription {
        raw: raw.text,
        filtered,
    }
}

/// Dispatches transcription to the local `whisper-server` or to OpenRouter,
/// per `/config`'s "Speech-to-text backend". The local engine stays running
/// either way, so switching back is instant.
pub struct TranscriptionEngine {
    local: std::sync::Arc<AsrEngine>,
    cloud: OpenRouterAsr,
}

impl TranscriptionEngine {
    pub fn new(local: std::sync::Arc<AsrEngine>) -> Self {
        Self {
            local,
            cloud: OpenRouterAsr::new(),
        }
    }

    pub fn local(&self) -> &std::sync::Arc<AsrEngine> {
        &self.local
    }

    pub fn openrouter(&self) -> &OpenRouterAsr {
        &self.cloud
    }

    /// Transcribes 16 kHz mono f32 PCM with the selected backend.
    ///
    /// A cloud failure falls back to the local engine rather than losing the
    /// utterance: the user already spoke, and answering late beats not
    /// answering. The fallback is logged at `warn` so it isn't silent.
    pub async fn transcribe(
        &self,
        backend: &Backend,
        samples: Vec<f32>,
        vocabulary_hints: &str,
        temperature: f32,
    ) -> Result<Transcription, AsrError> {
        let raw = match backend {
            Backend::Local => self.local.transcribe_raw(samples, temperature).await?,
            Backend::OpenRouter { api_key, model } => {
                let wav = encode_wav(&samples)?;
                match self.cloud.transcribe(api_key, model, wav).await {
                    Ok(raw) => raw,
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "cloud transcription failed; retrying this utterance on the local \
                             model so the turn isn't lost"
                        );
                        self.local.transcribe_raw(samples, temperature).await?
                    }
                }
            }
        };
        Ok(finish_transcription(raw, vocabulary_hints))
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

#[cfg(test)]
mod backend_tests {
    use super::*;

    fn raw(text: &str, language: Option<&str>) -> RawTranscript {
        RawTranscript {
            text: text.to_string(),
            language: language.map(|l| l.to_string()),
        }
    }

    #[test]
    fn local_is_the_default_for_anything_but_openrouter() {
        assert!(!Backend::from_config("local", "k", "m").is_cloud());
        assert!(!Backend::from_config("", "k", "m").is_cloud());
    }

    #[test]
    fn half_configured_cloud_falls_back_to_local() {
        assert!(!Backend::from_config("openrouter", "", "m").is_cloud());
        assert!(!Backend::from_config("openrouter", "k", "").is_cloud());
    }

    #[test]
    fn cloud_selected_with_key_and_model() {
        let b = Backend::from_config("OpenRouter", "sk-or-secret", "openai/whisper-1");
        assert!(b.is_cloud());
        assert_eq!(b.label(), "openrouter:openai/whisper-1");
        assert!(!b.label().contains("secret"));
    }

    /// Cloud providers answer with ISO codes, whisper.cpp with full names —
    /// both have to pass the same language gate.
    #[test]
    fn iso_codes_normalize_to_whisper_language_names() {
        assert_eq!(normalize_language("en"), "english");
        assert_eq!(normalize_language("ID"), "indonesian");
        assert_eq!(normalize_language("ar"), "arabic");
        assert_eq!(normalize_language("english"), "english");
        assert_eq!(normalize_language(" Indonesian "), "indonesian");
    }

    #[test]
    fn unknown_language_passes_through_and_is_then_rejected() {
        assert_eq!(normalize_language("ko"), "ko");
        let t = finish_transcription(raw("안녕하세요", Some("ko")), "");
        assert!(t.filtered.is_none(), "unsupported language must be dropped");
        assert_eq!(t.raw, "안녕하세요", "raw text is still kept for debugging");
    }

    #[test]
    fn iso_coded_supported_language_is_accepted() {
        // Regression: an "en" from a cloud provider must not be dropped just
        // because whisper.cpp would have said "english".
        let t = finish_transcription(raw("hello there", Some("en")), "");
        assert_eq!(t.filtered.as_deref(), Some("hello there"));
    }

    #[test]
    fn missing_language_is_allowed() {
        let t = finish_transcription(raw("hello there", None), "");
        assert_eq!(t.filtered.as_deref(), Some("hello there"));
    }

    /// A typical robot utterance must ask for far less than the full 30s
    /// window — that reduction is the whole point of the parameter.
    #[test]
    fn audio_ctx_shrinks_for_short_utterances() {
        let three_seconds = 3 * SAMPLE_RATE_HZ;
        let ctx = audio_ctx_for(three_seconds);
        assert!(
            ctx < WHISPER_FULL_AUDIO_CTX,
            "a 3s clip should not request the full 30s encoder window, got {ctx}"
        );
        assert!(ctx >= MIN_AUDIO_CTX, "must not drop below the safety floor");
    }

    /// Long audio must still get the full window rather than being silently
    /// truncated — that would drop the end of the utterance.
    #[test]
    fn audio_ctx_saturates_at_the_full_window_for_long_audio() {
        assert_eq!(
            audio_ctx_for(30 * SAMPLE_RATE_HZ),
            WHISPER_FULL_AUDIO_CTX,
            "a full-length clip needs the whole encoder window"
        );
        assert_eq!(
            audio_ctx_for(120 * SAMPLE_RATE_HZ),
            WHISPER_FULL_AUDIO_CTX,
            "over-long audio must clamp, never exceed whisper's maximum"
        );
    }

    /// Very short clips (a one-word answer) must not fall below the floor.
    #[test]
    fn audio_ctx_respects_the_floor_for_tiny_clips() {
        assert_eq!(audio_ctx_for(0), MIN_AUDIO_CTX);
        assert_eq!(audio_ctx_for(SAMPLE_RATE_HZ / 4), MIN_AUDIO_CTX);
    }

    #[test]
    fn noise_tags_are_filtered_for_either_backend() {
        let t = finish_transcription(raw("[BLANK_AUDIO]", Some("english")), "");
        assert!(t.filtered.is_none());
    }

    #[test]
    fn vocabulary_hints_apply_to_cloud_results_too() {
        let t = finish_transcription(raw("tajaka is here", Some("en")), "Tazakka");
        assert!(
            t.filtered.as_deref().is_some_and(|s| s.contains("Tazakka")),
            "got {:?}",
            t.filtered
        );
    }
}
