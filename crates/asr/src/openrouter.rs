//! Optional cloud speech-to-text via OpenRouter's OpenAI-compatible
//! `/audio/transcriptions` endpoint.
//!
//! Opt-in only: `Backend::Local` (the bundled `whisper-server`) is the
//! default and the only one that works with no network. Selecting the cloud
//! backend **sends recorded audio off the device** — every utterance the
//! robot hears is uploaded to OpenRouter and on to the upstream provider.
//!
//! Post-processing (noise-tag filtering, language gating, vocabulary
//! correction) is deliberately *not* done here: it lives in
//! [`crate::TranscriptionEngine`] so both backends behave identically. This
//! module's only job is audio in, raw text out.

use std::time::Duration;

use serde::Deserialize;

use crate::AsrError;

const API_BASE: &str = "https://openrouter.ai/api/v1";
const REFERER: &str = "https://github.com/robot-voice-assistant";
const TITLE: &str = "Robot Voice Assistant";

/// Uploading audio and waiting for a transcript sits directly in the
/// conversation's critical path, so this is far tighter than the LLM's
/// timeout — a slow transcription is worse than falling back to a retry.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(45);

/// What a transcription backend returns before any filtering.
#[derive(Debug, Clone)]
pub struct RawTranscript {
    pub text: String,
    /// Full lowercase language name when the provider reports one, matching
    /// whisper.cpp's `whisper_lang_str_full` convention so
    /// [`crate::ALLOWED_LANGUAGES`] can be applied to either backend.
    pub language: Option<String>,
}

#[derive(Deserialize)]
struct TranscriptionResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Deserialize)]
struct ApiError {
    message: String,
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    error: ApiError,
}

pub struct OpenRouterAsr {
    http: reqwest::Client,
}

impl Default for OpenRouterAsr {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenRouterAsr {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::new(),
        }
    }

    fn error_from(status: reqwest::StatusCode, body: String) -> AsrError {
        let detail = serde_json::from_str::<ErrorEnvelope>(&body)
            .map(|e| e.error.message)
            .unwrap_or_else(|_| {
                if body.trim().is_empty() {
                    status.to_string()
                } else {
                    body.chars().take(300).collect()
                }
            });
        AsrError::Cloud(format!(
            "OpenRouter transcription failed ({status}): {detail}"
        ))
    }

    /// Transcribes a WAV byte buffer (16 kHz mono, as produced by
    /// [`crate::encode_wav`]).
    pub async fn transcribe(
        &self,
        api_key: &str,
        model: &str,
        wav_bytes: Vec<u8>,
    ) -> Result<RawTranscript, AsrError> {
        let part = reqwest::multipart::Part::bytes(wav_bytes)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| AsrError::Cloud(e.to_string()))?;
        let form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("model", model.to_string())
            // `verbose_json` is what carries the detected language back, which
            // the shared language gate needs.
            .text("response_format", "verbose_json");

        let response = self
            .http
            .post(format!("{API_BASE}/audio/transcriptions"))
            .bearer_auth(api_key)
            .header("HTTP-Referer", REFERER)
            .header("X-Title", TITLE)
            .timeout(REQUEST_TIMEOUT)
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                AsrError::Cloud(format!(
                    "could not reach OpenRouter for transcription (check the network, or switch \
                     speech-to-text back to offline in /config): {e}"
                ))
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Self::error_from(status, body));
        }

        let body: TranscriptionResponse = response
            .json()
            .await
            .map_err(|e| AsrError::Cloud(format!("unexpected transcription response: {e}")))?;

        Ok(RawTranscript {
            text: body.text,
            // Providers vary between "en" and "english"; normalize case here
            // and let the shared gate handle the rest.
            language: body.language.map(|l| l.to_lowercase()),
        })
    }
}
