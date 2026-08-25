//! Endpoints backing `/config`'s "Online (OpenRouter)" section: the model
//! catalogue for its dropdown, and a connection test.
//!
//! Both reach the internet, which nothing else in this project does. They are
//! only ever called from the config page, never from a chat or voice turn, so
//! a robot left on the local backend still makes no outbound requests.

use axum::extract::State;
use axum::Json;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::error::ApiError;
use crate::state::AppState;

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenRouterModelOption {
    pub id: String,
    pub name: String,
    pub context_length: Option<u32>,
    /// USD per million prompt tokens, when OpenRouter states a fixed price.
    pub prompt_price_per_m: Option<f64>,
    pub completion_price_per_m: Option<f64>,
    /// Used by `/config` to show only models capable of each job: `audio` in
    /// for speech-to-text, `audio` out for text-to-speech.
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenRouterModels {
    pub models: Vec<OpenRouterModelOption>,
}

/// Lists the models OpenRouter currently offers.
///
/// Needs no API key (OpenRouter's catalogue is public), so the dropdown can
/// be populated before a key is saved. Requires internet access; when there
/// is none this returns an error the page shows inline, and the model field
/// still accepts a typed id so a known model can be configured offline.
#[utoipa::path(
    get,
    path = "/api/openrouter/models",
    tag = "openrouter",
    responses(
        (status = 200, description = "Available models", body = OpenRouterModels),
        (status = 502, description = "OpenRouter unreachable or returned an error"),
    )
)]
pub async fn list_openrouter_models(
    State(state): State<AppState>,
    axum::extract::Query(q): axum::extract::Query<ModelsQuery>,
) -> Result<Json<OpenRouterModels>, ApiError> {
    let provider = llm::CloudProvider::from_kind(q.provider.as_deref().unwrap_or("openrouter"))
        .unwrap_or(llm::CloudProvider::OpenRouter);
    let config = state.db.get_config().await?;
    // Groq requires auth even to list models; OpenRouter does not, so an
    // empty key there still returns the public catalogue.
    let api_key = match provider {
        llm::CloudProvider::Groq => config.groq_api_key.clone(),
        llm::CloudProvider::OpenRouter => config.openrouter_api_key.clone(),
    };
    let models = state
        .llm
        .openrouter()
        .list_models(provider, &api_key)
        .await
        .map_err(|e| ApiError::BadGateway(e.to_string()))?;

    Ok(Json(OpenRouterModels {
        models: models
            .into_iter()
            .map(|m| OpenRouterModelOption {
                id: m.id,
                name: m.name,
                context_length: m.context_length,
                prompt_price_per_m: m.prompt_price_per_m,
                completion_price_per_m: m.completion_price_per_m,
                input_modalities: m.input_modalities,
                output_modalities: m.output_modalities,
            })
            .collect(),
    }))
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct TestRequest {
    /// Key to test. Omit (or leave empty) to test the one already saved —
    /// which is how the page verifies a stored key without ever having to
    /// receive it back from the server.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Model to test. Omit to use the provider's saved model.
    #[serde(default)]
    pub model: Option<String>,
    /// Which cloud service to test: `"openrouter"` (default) or `"groq"`.
    /// Sent by the page so a provider can be verified before it is saved.
    #[serde(default)]
    pub provider: Option<String>,
}

/// Query for `GET /api/openrouter/models`.
#[derive(Debug, serde::Deserialize)]
pub struct ModelsQuery {
    /// `"openrouter"` (default) or `"groq"`.
    #[serde(default)]
    pub provider: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct TestResponse {
    pub ok: bool,
    /// Human-readable outcome — the model's reply on success, or the API's
    /// own error message ("No auth credentials found", a rate-limit notice,
    /// "no route to host") on failure, which is what makes this button
    /// useful rather than a bare pass/fail.
    pub message: String,
}

/// Sends one tiny real completion to verify key + model + connectivity.
///
/// Always returns 200 with `ok: false` on failure rather than an HTTP error:
/// the page renders the message inline either way, and a failed *test* is a
/// normal outcome of pressing a test button, not a broken request.
#[utoipa::path(
    post,
    path = "/api/openrouter/test",
    tag = "openrouter",
    request_body = TestRequest,
    responses((status = 200, description = "Test outcome", body = TestResponse))
)]
pub async fn test_openrouter(
    State(state): State<AppState>,
    Json(req): Json<TestRequest>,
) -> Result<Json<TestResponse>, ApiError> {
    let config = state.db.get_config().await?;

    // Default to OpenRouter so an older client that sends no provider keeps
    // behaving exactly as before.
    let provider = llm::CloudProvider::from_kind(
        req.provider.as_deref().unwrap_or("openrouter"),
    )
    .unwrap_or(llm::CloudProvider::OpenRouter);
    let (stored_key, stored_model) = match provider {
        llm::CloudProvider::Groq => (&config.groq_api_key, &config.groq_model),
        llm::CloudProvider::OpenRouter => {
            (&config.openrouter_api_key, &config.openrouter_model)
        }
    };

    let api_key = req
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .unwrap_or(stored_key)
        .to_string();
    let model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(stored_model)
        .to_string();

    if api_key.trim().is_empty() {
        return Ok(Json(TestResponse {
            ok: false,
            message: "No API key. Paste one above, or save one first.".to_string(),
        }));
    }
    if model.trim().is_empty() {
        return Ok(Json(TestResponse {
            ok: false,
            message: "No model selected. Pick or type a model id first.".to_string(),
        }));
    }

    match state.llm.openrouter().test(provider, &api_key, &model).await {
        Ok(reply) => {
            tracing::info!(provider = provider.name(), model = %model, "cloud connection test succeeded");
            Ok(Json(TestResponse {
                ok: true,
                message: format!("Connected. {model} replied: \"{reply}\""),
            }))
        }
        Err(e) => {
            // Deliberately logged at warn, not error: a failed test is the
            // user diagnosing their own setup, not a server fault.
            tracing::warn!(model = %model, error = %e, "OpenRouter connection test failed");
            Ok(Json(TestResponse {
                ok: false,
                message: e.to_string(),
            }))
        }
    }
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct TtsModelOption {
    pub id: String,
    pub name: String,
    /// True for ids that aren't in OpenRouter's chat catalogue but are known
    /// to serve `/audio/speech` — the UI labels these so it's clear they're
    /// suggestions rather than confirmed-available for a given account.
    pub suggested: bool,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct TtsModels {
    pub models: Vec<TtsModelOption>,
    /// Voice names an OpenAI-compatible `/audio/speech` accepts.
    pub voices: Vec<String>,
}

/// Models and voices offered for cloud text-to-speech.
///
/// The chat catalogue is a poor source here: only a handful of chat models
/// declare audio output, and two of those generate *music*, not speech. The
/// dedicated speech models that actually serve `/audio/speech` don't appear
/// in it at all. So this merges both — catalogue models that emit audio, plus
/// a curated list of known speech models — and the UI marks which is which.
/// "Test voice" is what proves a given choice works for a given account.
#[utoipa::path(
    get,
    path = "/api/openrouter/tts-models",
    tag = "openrouter",
    responses((status = 200, description = "Speech models and voices", body = TtsModels))
)]
pub async fn list_tts_models(State(state): State<AppState>) -> Json<TtsModels> {
    let mut models: Vec<TtsModelOption> = tts::SUGGESTED_TTS_MODELS
        .iter()
        .map(|id| TtsModelOption {
            id: (*id).to_string(),
            name: (*id).to_string(),
            suggested: true,
        })
        .collect();

    // Best-effort: with no internet the curated list alone is still useful,
    // so a catalogue failure must not fail the request.
    if let Ok(catalogue) = state
        .llm
        .openrouter()
        .list_models(llm::CloudProvider::OpenRouter, "")
        .await
    {
        for m in catalogue {
            if !m.output_modalities.iter().any(|x| x == "audio") {
                continue;
            }
            if models.iter().any(|existing| existing.id == m.id) {
                continue;
            }
            models.push(TtsModelOption {
                id: m.id,
                name: m.name,
                suggested: false,
            });
        }
    }

    Json(TtsModels {
        models,
        voices: tts::OPENAI_COMPATIBLE_VOICES
            .iter()
            .map(|v| (*v).to_string())
            .collect(),
    })
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct VoiceTestRequest {
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub voice: Option<String>,
}

/// Synthesizes a short phrase with the cloud backend and returns it as WAV,
/// so a model/voice choice can be *heard* before it is saved.
///
/// Returns 502 with the provider's own message on failure, which the page
/// shows inline — finding a working speech model is otherwise trial and error.
#[utoipa::path(
    post,
    path = "/api/openrouter/test-voice",
    tag = "openrouter",
    request_body = VoiceTestRequest,
    responses(
        (status = 200, description = "WAV audio", content_type = "audio/wav"),
        (status = 502, description = "Provider rejected the request"),
    )
)]
pub async fn test_openrouter_voice(
    State(state): State<AppState>,
    Json(req): Json<VoiceTestRequest>,
) -> Result<impl axum::response::IntoResponse, ApiError> {
    let config = state.db.get_config().await?;
    let pick = |given: Option<&str>, saved: &str| -> String {
        given
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .unwrap_or(saved)
            .to_string()
    };
    let api_key = pick(req.api_key.as_deref(), &config.openrouter_api_key);
    let model = pick(req.model.as_deref(), &config.openrouter_tts_model);
    let voice = pick(req.voice.as_deref(), &config.openrouter_tts_voice);

    if api_key.is_empty() {
        return Err(ApiError::BadRequest(
            "No API key. Paste one in the LLM backend section, or save one first.".to_string(),
        ));
    }
    if model.is_empty() {
        return Err(ApiError::BadRequest(
            "No speech model selected. Pick or type a model id first.".to_string(),
        ));
    }

    let out = state
        .tts
        .openrouter()
        .synthesize(&api_key, &model, &voice, "Hello, this is the robot voice.")
        .await
        .map_err(|e| ApiError::BadGateway(e.to_string()))?;

    tracing::info!(model = %model, voice = %voice, "OpenRouter voice test succeeded");
    let wav = encode_wav(&out.samples, out.sample_rate)
        .map_err(|e| ApiError::Internal(format!("failed to encode preview audio: {e}")))?;
    Ok((
        [(axum::http::header::CONTENT_TYPE, "audio/wav")],
        wav,
    ))
}

fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut buf, spec).map_err(|e| e.to_string())?;
        for &s in samples {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)
                .map_err(|e| e.to_string())?;
        }
        w.finalize().map_err(|e| e.to_string())?;
    }
    Ok(buf.into_inner())
}
