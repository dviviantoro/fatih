//! Optional cloud text-to-speech via OpenRouter's OpenAI-compatible
//! `/audio/speech` endpoint.
//!
//! Opt-in only: the local Supertonic engine is the default and the only one
//! that works with no network. Selecting the cloud backend **sends the text
//! of every spoken reply off the device**.
//!
//! ## Why WAV, not MP3
//!
//! The playback path takes f32 PCM plus a sample rate, so anything the
//! provider returns has to be decoded first. `wav` is requested because it is
//! self-describing — the header carries the real sample rate, which matters
//! since providers differ (24 kHz is common, Supertonic is 44.1 kHz) and
//! guessing wrong makes speech play back at the wrong pitch. Raw `pcm` would
//! need that rate assumed, and `mp3`/`opus` would need a decoder dependency.
//! If a provider ignores the request and sends headerless audio anyway, the
//! decoder falls back to 24 kHz mono s16le, which is what OpenAI's `pcm`
//! format is defined as.

use std::time::Duration;

use serde::Deserialize;

use crate::TtsError;

const API_BASE: &str = "https://openrouter.ai/api/v1";
const REFERER: &str = "https://github.com/robot-voice-assistant";
const TITLE: &str = "Robot Voice Assistant";

/// Synthesis is in the critical path of a spoken reply — the user is already
/// waiting — so this is tight compared to the LLM's.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(45);

/// Assumed format when a provider returns headerless audio despite `wav`
/// being requested; matches OpenAI's documented `pcm` output.
const FALLBACK_SAMPLE_RATE: u32 = 24_000;

/// Voices offered by OpenAI-compatible `/audio/speech` implementations.
/// Presented as a dropdown in `/config`; the field also accepts a typed name
/// so a provider-specific voice still works.
pub const OPENAI_COMPATIBLE_VOICES: &[&str] = &[
    "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse",
];

/// Dedicated speech models that serve `/audio/speech` but do **not** appear
/// in OpenRouter's chat-model catalogue (that list only describes models
/// reachable through `/chat/completions`). Offered as suggestions so the
/// dropdown isn't empty; "Test voice" is what confirms one actually works
/// for a given account.
pub const SUGGESTED_TTS_MODELS: &[&str] = &[
    "openai/gpt-4o-mini-tts",
    "openai/tts-1",
    "openai/tts-1-hd",
    "openai/gpt-audio",
    "openai/gpt-audio-mini",
];

#[derive(Deserialize)]
struct ApiError {
    message: String,
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    error: ApiError,
}

/// Decoded audio ready for the playback sink.
#[derive(Debug, Clone)]
pub struct Synthesized {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

pub struct OpenRouterTts {
    http: reqwest::Client,
}

impl Default for OpenRouterTts {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenRouterTts {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::new(),
        }
    }

    fn error_from(status: reqwest::StatusCode, body: String) -> TtsError {
        let detail = serde_json::from_str::<ErrorEnvelope>(&body)
            .map(|e| e.error.message)
            .unwrap_or_else(|_| {
                if body.trim().is_empty() {
                    status.to_string()
                } else {
                    body.chars().take(300).collect()
                }
            });
        TtsError::Cloud(format!("OpenRouter speech failed ({status}): {detail}"))
    }

    /// Synthesizes `text` and returns decoded PCM.
    pub async fn synthesize(
        &self,
        api_key: &str,
        model: &str,
        voice: &str,
        text: &str,
    ) -> Result<Synthesized, TtsError> {
        let body = serde_json::json!({
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
        });

        let response = self
            .http
            .post(format!("{API_BASE}/audio/speech"))
            .bearer_auth(api_key)
            .header("HTTP-Referer", REFERER)
            .header("X-Title", TITLE)
            .timeout(REQUEST_TIMEOUT)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                TtsError::Cloud(format!(
                    "could not reach OpenRouter for speech (check the network, or switch \
                     text-to-speech back to offline in /config): {e}"
                ))
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Self::error_from(status, body));
        }

        let bytes = response
            .bytes()
            .await
            .map_err(|e| TtsError::Cloud(format!("failed to read speech audio: {e}")))?;

        decode_audio(&bytes)
    }
}

/// Decodes a WAV payload to mono f32, falling back to headerless 24 kHz
/// s16le when the bytes aren't a WAV at all.
///
/// Multi-channel input is downmixed: the playback queue is mono, and playing
/// interleaved stereo as if it were mono would double the pitch.
pub fn decode_audio(bytes: &[u8]) -> Result<Synthesized, TtsError> {
    match hound::WavReader::new(std::io::Cursor::new(bytes)) {
        Ok(reader) => {
            let spec = reader.spec();
            let channels = spec.channels.max(1) as usize;
            let raw: Vec<f32> = match spec.sample_format {
                hound::SampleFormat::Float => reader
                    .into_samples::<f32>()
                    .filter_map(Result::ok)
                    .collect(),
                hound::SampleFormat::Int => {
                    let scale = match spec.bits_per_sample {
                        8 => i8::MAX as f32,
                        16 => i16::MAX as f32,
                        24 => 8_388_607.0,
                        _ => i32::MAX as f32,
                    };
                    reader
                        .into_samples::<i32>()
                        .filter_map(Result::ok)
                        .map(|s| s as f32 / scale)
                        .collect()
                }
            };
            let samples = if channels > 1 {
                raw.chunks(channels)
                    .map(|f| f.iter().sum::<f32>() / channels as f32)
                    .collect()
            } else {
                raw
            };
            Ok(Synthesized {
                samples,
                sample_rate: spec.sample_rate,
            })
        }
        Err(_) => {
            if bytes.len() < 2 {
                return Err(TtsError::Cloud(
                    "speech response contained no audio".to_string(),
                ));
            }
            tracing::warn!(
                bytes = bytes.len(),
                "speech response was not WAV; assuming headerless 24kHz mono s16le"
            );
            let samples = bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / i16::MAX as f32)
                .collect();
            Ok(Synthesized {
                samples,
                sample_rate: FALLBACK_SAMPLE_RATE,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut buf, spec).expect("writer");
            for &s in samples {
                w.write_sample(s).expect("write");
            }
            w.finalize().expect("finalize");
        }
        buf.into_inner()
    }

    #[test]
    fn decodes_mono_wav_and_keeps_its_sample_rate() {
        // The rate must come from the header, not be assumed — guessing wrong
        // is what makes cloud speech play back at the wrong pitch.
        let bytes = wav(24_000, 1, &[0, i16::MAX, 0, i16::MIN]);
        let out = decode_audio(&bytes).expect("decode");
        assert_eq!(out.sample_rate, 24_000);
        assert_eq!(out.samples.len(), 4);
        assert!((out.samples[1] - 1.0).abs() < 0.001);
    }

    #[test]
    fn decodes_a_different_sample_rate_too() {
        let bytes = wav(44_100, 1, &[0, 0, 0]);
        assert_eq!(decode_audio(&bytes).expect("decode").sample_rate, 44_100);
    }

    #[test]
    fn stereo_is_downmixed_to_mono_preserving_length_per_frame() {
        // Interleaved L,R,L,R -> 2 frames. Playing this as mono without
        // downmixing would play back at double speed.
        let bytes = wav(24_000, 2, &[i16::MAX, i16::MAX, i16::MIN, i16::MIN]);
        let out = decode_audio(&bytes).expect("decode");
        assert_eq!(out.samples.len(), 2);
        assert!((out.samples[0] - 1.0).abs() < 0.001);
        assert!((out.samples[1] + 1.0).abs() < 0.001);
    }

    #[test]
    fn headerless_audio_falls_back_to_24k_mono() {
        let raw: Vec<u8> = [0i16, i16::MAX, 0, i16::MIN]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let out = decode_audio(&raw).expect("decode");
        assert_eq!(out.sample_rate, FALLBACK_SAMPLE_RATE);
        assert_eq!(out.samples.len(), 4);
    }

    #[test]
    fn empty_response_is_an_error_not_a_panic() {
        assert!(decode_audio(&[]).is_err());
    }

    #[test]
    fn suggested_models_and_voices_are_non_empty_and_unique() {
        assert!(!SUGGESTED_TTS_MODELS.is_empty());
        let mut v = OPENAI_COMPATIBLE_VOICES.to_vec();
        v.sort_unstable();
        let before = v.len();
        v.dedup();
        assert_eq!(v.len(), before, "voice list must not contain duplicates");
    }
}
