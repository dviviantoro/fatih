//! OpenRouter chat backend — the *optional, opt-in* cloud alternative to the
//! local llama.cpp engine.
//!
//! **This is the one place in the project that talks to a cloud service.**
//! The platform is otherwise fully offline by design (see `CLAUDE.md`), and
//! it stays that way unless someone explicitly selects "Online (OpenRouter)"
//! in `/config` *and* supplies an API key. `Backend::Local` remains the
//! default, and every code path falls back to it when the cloud backend is
//! not fully configured — so a missing key degrades to a working local robot
//! rather than a mute one.
//!
//! Text sent to this backend leaves the device: prompts, conversation
//! history, and any retrieved document excerpts are transmitted to
//! OpenRouter and on to whichever upstream provider serves the chosen model.

use std::time::Duration;

use futures_util::StreamExt;
use serde::Deserialize;
use tokio::sync::mpsc;

use crate::{ChatMessage, GenerationConfig, LlmError};

const API_BASE: &str = "https://openrouter.ai/api/v1";
const GROQ_API_BASE: &str = "https://api.groq.com/openai/v1";

/// Which OpenAI-compatible cloud service a request goes to.
///
/// Both providers speak the same `/chat/completions` and `/models` dialect,
/// so they share one client — only the base URL, the courtesy headers, and
/// the name used in error messages differ. Groq is worth having alongside
/// OpenRouter specifically because its inference is fast enough that a cloud
/// round-trip can beat local generation on this board.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudProvider {
    OpenRouter,
    Groq,
}

impl CloudProvider {
    /// Parses the `llm_backend` config value. Anything unrecognized (including
    /// `"local"`) is not a cloud provider.
    pub fn from_kind(kind: &str) -> Option<Self> {
        if kind.eq_ignore_ascii_case("openrouter") {
            Some(Self::OpenRouter)
        } else if kind.eq_ignore_ascii_case("groq") {
            Some(Self::Groq)
        } else {
            None
        }
    }

    pub fn base_url(&self) -> &'static str {
        match self {
            Self::OpenRouter => API_BASE,
            Self::Groq => GROQ_API_BASE,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter",
            Self::Groq => "Groq",
        }
    }

    /// OpenRouter uses these to attribute traffic on its dashboard; Groq
    /// ignores them, so they are only sent where they mean something.
    fn attribution_headers(&self) -> bool {
        matches!(self, Self::OpenRouter)
    }
}

/// Applies provider-specific headers to a request builder.
fn with_provider_headers(
    req: reqwest::RequestBuilder,
    provider: CloudProvider,
) -> reqwest::RequestBuilder {
    if provider.attribution_headers() {
        req.header("HTTP-Referer", REFERER).header("X-Title", TITLE)
    } else {
        req
    }
}

/// Sent so usage shows up sensibly in an OpenRouter dashboard rather than as
/// anonymous traffic. Neither header is required by the API.
const REFERER: &str = "https://github.com/robot-voice-assistant";
const TITLE: &str = "Robot Voice Assistant";

/// Connect/response timeout for the streaming call. Generous, because a
/// cold upstream model can take a while to emit its first token.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Much shorter for the non-streaming helpers (model list, connection test) —
/// those back UI buttons, where waiting two minutes is never the right answer.
const HELPER_TIMEOUT: Duration = Duration::from_secs(20);

/// One model offered by OpenRouter, trimmed to what `/config` needs.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenRouterModel {
    /// Fully-qualified id to send as `model`, e.g. `anthropic/claude-3.5-sonnet`.
    pub id: String,
    pub name: String,
    /// Context window in tokens, when the API reports one.
    pub context_length: Option<u32>,
    /// USD per million prompt tokens, when the API reports a numeric price.
    pub prompt_price_per_m: Option<f64>,
    pub completion_price_per_m: Option<f64>,
    /// e.g. `["text","audio"]`. Lets `/config` show only the models that can
    /// actually do a given job — speech-to-text needs `audio` in, and
    /// text-to-speech needs `audio` out — instead of offering all 400+ for
    /// every stage.
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
}

#[derive(Deserialize)]
struct ModelsEnvelope {
    data: Vec<RawModel>,
}

#[derive(Deserialize)]
struct RawModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    pricing: Option<RawPricing>,
    #[serde(default)]
    architecture: Option<RawArchitecture>,
}

#[derive(Deserialize)]
struct RawArchitecture {
    #[serde(default)]
    input_modalities: Vec<String>,
    #[serde(default)]
    output_modalities: Vec<String>,
}

#[derive(Deserialize)]
struct RawPricing {
    /// OpenRouter sends prices as *strings* of USD per token (e.g.
    /// "0.000003"), not numbers, and uses "-1" for "variable/unknown".
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    completion: Option<String>,
}

fn per_million(raw: &Option<String>) -> Option<f64> {
    let v: f64 = raw.as_ref()?.parse().ok()?;
    if v < 0.0 {
        return None;
    }
    Some(v * 1_000_000.0)
}

/// A streamed chunk of an OpenAI-compatible chat completion.
#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    error: Option<ApiError>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Option<Delta>,
}

#[derive(Deserialize)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
struct ApiError {
    message: String,
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    error: ApiError,
}

/// Non-streaming completion, used by the connection test.
#[derive(Deserialize)]
struct CompletionEnvelope {
    #[serde(default)]
    choices: Vec<CompletionChoice>,
}

#[derive(Deserialize)]
struct CompletionChoice {
    #[serde(default)]
    message: Option<CompletionMessage>,
}

#[derive(Deserialize)]
struct CompletionMessage {
    #[serde(default)]
    content: Option<String>,
}

pub struct OpenRouterClient {
    http: reqwest::Client,
}

impl Default for OpenRouterClient {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenRouterClient {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::new(),
        }
    }

    fn body(model: &str, messages: &[ChatMessage], config: &GenerationConfig, stream: bool) -> serde_json::Value {
        serde_json::json!({
            "model": model,
            "stream": stream,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "messages": messages
                .iter()
                .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
                .collect::<Vec<_>>(),
        })
    }

    /// Turns a non-2xx response into an error carrying the API's own message
    /// where there is one — "No auth credentials found" is far more useful to
    /// show in `/config` than a bare 401.
    async fn error_from(
        provider: CloudProvider,
        status: reqwest::StatusCode,
        body: String,
    ) -> LlmError {
        let detail = serde_json::from_str::<ErrorEnvelope>(&body)
            .map(|e| e.error.message)
            .unwrap_or_else(|_| {
                if body.trim().is_empty() {
                    status.to_string()
                } else {
                    body.chars().take(300).collect()
                }
            });
        LlmError::Cloud(format!(
            "{} request failed ({status}): {detail}",
            provider.name()
        ))
    }

    /// Streams assistant text pieces, matching `LlmEngine::generate_chat_stream`'s
    /// channel shape so downstream sentence-chunking and TTS handoff are
    /// identical whichever backend produced the tokens.
    pub fn chat_stream(
        &self,
        provider: CloudProvider,
        api_key: &str,
        model: &str,
        messages: &[ChatMessage],
        config: GenerationConfig,
    ) -> mpsc::Receiver<Result<String, LlmError>> {
        let (tx, rx) = mpsc::channel(32);
        let http = self.http.clone();
        let body = Self::body(model, messages, &config, true);
        let key = api_key.to_string();
        let model = model.to_string();

        tokio::spawn(async move {
            let response = with_provider_headers(
                http.post(format!("{}/chat/completions", provider.base_url()))
                    .bearer_auth(&key),
                provider,
            )
            .timeout(REQUEST_TIMEOUT)
            .json(&body)
            .send()
            .await;

            let response = match response {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx
                        .send(Err(LlmError::Cloud(format!(
                            "could not reach OpenRouter (check the network, or switch back to \
                             the offline model in /config): {e}"
                        ))))
                        .await;
                    return;
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                let _ = tx.send(Err(Self::error_from(provider, status, body).await)).await;
                return;
            }

            tracing::debug!(model = %model, "OpenRouter stream opened");
            let mut stream = response.bytes_stream();
            // SSE frames can be split across TCP reads, so accumulate and only
            // consume whole lines.
            let mut buf = String::new();
            while let Some(chunk) = stream.next().await {
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx
                            .send(Err(LlmError::Cloud(format!(
                                "OpenRouter stream ended early: {e}"
                            ))))
                            .await;
                        return;
                    }
                };
                buf.push_str(&String::from_utf8_lossy(&chunk));

                while let Some(newline) = buf.find('\n') {
                    let line = buf[..newline].trim().to_string();
                    buf.drain(..=newline);

                    // Keep-alive comments (": OPENROUTER PROCESSING") and blank
                    // separators are normal traffic, not data.
                    if line.is_empty() || line.starts_with(':') {
                        continue;
                    }
                    let Some(payload) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let payload = payload.trim();
                    if payload == "[DONE]" {
                        return;
                    }
                    let Ok(parsed) = serde_json::from_str::<StreamChunk>(payload) else {
                        // A frame we don't understand isn't worth killing the
                        // whole turn over.
                        tracing::debug!(payload, "skipping unparseable OpenRouter frame");
                        continue;
                    };
                    if let Some(err) = parsed.error {
                        let _ = tx
                            .send(Err(LlmError::Cloud(format!(
                                "OpenRouter error mid-stream: {}",
                                err.message
                            ))))
                            .await;
                        return;
                    }
                    let piece = parsed
                        .choices
                        .first()
                        .and_then(|c| c.delta.as_ref())
                        .and_then(|d| d.content.clone())
                        .unwrap_or_default();
                    if piece.is_empty() {
                        continue;
                    }
                    // Receiver dropped (client hung up / barge-in) — stop
                    // pulling tokens we'd only throw away.
                    if tx.send(Ok(piece)).await.is_err() {
                        return;
                    }
                }
            }
        });

        rx
    }

    /// Every model OpenRouter currently offers, sorted by id. No API key
    /// required, so `/config` can populate its dropdown before one is saved.
    pub async fn list_models(
        &self,
        provider: CloudProvider,
        api_key: &str,
    ) -> Result<Vec<OpenRouterModel>, LlmError> {
        let response = self
            .http
            .get(format!("{}/models", provider.base_url()))
            .bearer_auth(api_key)
            .timeout(HELPER_TIMEOUT)
            .send()
            .await
            .map_err(|e| {
                LlmError::Cloud(format!("could not reach OpenRouter to list models: {e}"))
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Self::error_from(provider, status, body).await);
        }

        let envelope: ModelsEnvelope = response
            .json()
            .await
            .map_err(|e| LlmError::Cloud(format!("unexpected model list from OpenRouter: {e}")))?;

        let mut models: Vec<OpenRouterModel> = envelope
            .data
            .into_iter()
            .map(|m| {
                let (input_modalities, output_modalities) = m
                    .architecture
                    .map(|a| (a.input_modalities, a.output_modalities))
                    .unwrap_or_default();
                OpenRouterModel {
                    name: m.name.unwrap_or_else(|| m.id.clone()),
                    context_length: m.context_length,
                    prompt_price_per_m: m.pricing.as_ref().and_then(|p| per_million(&p.prompt)),
                    completion_price_per_m: m
                        .pricing
                        .as_ref()
                        .and_then(|p| per_million(&p.completion)),
                    input_modalities,
                    output_modalities,
                    id: m.id,
                }
            })
            .collect();
        models.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(models)
    }

    /// One tiny real completion, so `/config`'s "Test connection" button can
    /// tell "the key works" apart from "the key is wrong" apart from "there is
    /// no route to the internet" — each of which needs a different fix.
    pub async fn test(
        &self,
        provider: CloudProvider,
        api_key: &str,
        model: &str,
    ) -> Result<String, LlmError> {
        let messages = [ChatMessage {
            role: "user".to_string(),
            content: "Reply with the single word: ok".to_string(),
        }];
        let config = GenerationConfig {
            max_tokens: 16,
            ..GenerationConfig::default()
        };
        let response = self
            .http
            .post(format!("{}/chat/completions", provider.base_url()));
        let response = with_provider_headers(response, provider)
            .bearer_auth(api_key)
            .timeout(HELPER_TIMEOUT)
            .json(&Self::body(model, &messages, &config, false))
            .send()
            .await
            .map_err(|e| LlmError::Cloud(format!("could not reach OpenRouter: {e}")))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Self::error_from(provider, status, body).await);
        }

        let envelope: CompletionEnvelope = response
            .json()
            .await
            .map_err(|e| LlmError::Cloud(format!("unexpected reply from OpenRouter: {e}")))?;
        Ok(envelope
            .choices
            .first()
            .and_then(|c| c.message.as_ref())
            .and_then(|m| m.content.clone())
            .unwrap_or_default()
            .trim()
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pricing_strings_convert_to_per_million() {
        assert_eq!(per_million(&Some("0.000003".to_string())), Some(3.0));
        assert_eq!(per_million(&Some("0".to_string())), Some(0.0));
    }

    #[test]
    fn unknown_or_variable_pricing_is_none() {
        // OpenRouter uses "-1" for models whose price it can't state.
        assert_eq!(per_million(&Some("-1".to_string())), None);
        assert_eq!(per_million(&None), None);
        assert_eq!(per_million(&Some("not a number".to_string())), None);
    }

    #[test]
    fn request_body_carries_the_streaming_flag_and_messages() {
        let msgs = [ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let body = OpenRouterClient::body("x/y", &msgs, &GenerationConfig::default(), true);
        assert_eq!(body["model"], "x/y");
        assert_eq!(body["stream"], true);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn stream_chunk_parses_a_content_delta() {
        let c: StreamChunk =
            serde_json::from_str(r#"{"choices":[{"delta":{"content":"hello"}}]}"#).expect("parse");
        assert_eq!(
            c.choices[0].delta.as_ref().and_then(|d| d.content.clone()),
            Some("hello".to_string())
        );
    }

    #[test]
    fn stream_chunk_tolerates_role_only_and_empty_deltas() {
        // The first frame of an OpenAI-compatible stream carries the role and
        // no content; the last carries finish_reason and no delta at all.
        let c: StreamChunk =
            serde_json::from_str(r#"{"choices":[{"delta":{"role":"assistant"}}]}"#).expect("parse");
        assert!(c.choices[0].delta.as_ref().and_then(|d| d.content.clone()).is_none());
        let c: StreamChunk =
            serde_json::from_str(r#"{"choices":[{"finish_reason":"stop"}]}"#).expect("parse");
        assert!(c.choices[0].delta.is_none());
    }

    #[test]
    fn error_frames_are_recognized() {
        let c: StreamChunk =
            serde_json::from_str(r#"{"error":{"message":"rate limited"}}"#).expect("parse");
        assert_eq!(c.error.map(|e| e.message), Some("rate limited".to_string()));
    }

    #[test]
    fn models_envelope_parses_and_skips_missing_optional_fields() {
        let raw = r#"{"data":[
            {"id":"a/b","name":"A B","context_length":8192,
             "pricing":{"prompt":"0.000001","completion":"0.000002"}},
            {"id":"c/d"}
        ]}"#;
        let env: ModelsEnvelope = serde_json::from_str(raw).expect("parse");
        assert_eq!(env.data.len(), 2);
        assert_eq!(env.data[1].id, "c/d");
        assert!(env.data[1].context_length.is_none());
    }
}
