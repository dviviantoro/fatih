use std::io::Cursor;

use axum::extract::{Path, State};
use axum::http::header;
use axum::response::IntoResponse;
use axum::Json;
use db::Voice;

use crate::error::ApiError;
use crate::state::AppState;

const PREVIEW_TEXT: &str = "Hello, this is a preview of my voice.";

#[utoipa::path(
    get,
    path = "/api/voices",
    tag = "voices",
    responses((status = 200, description = "OK", body = [Voice]))
)]
pub async fn list_voices(State(state): State<AppState>) -> Result<Json<Vec<Voice>>, ApiError> {
    Ok(Json(state.db.list_voices().await?))
}

#[utoipa::path(
    post,
    path = "/api/voices/{id}/preview",
    tag = "voices",
    params(("id" = String, Path, description = "Voice id")),
    responses(
        (status = 200, description = "WAV audio", content_type = "audio/wav"),
        (status = 404, description = "Not found")
    )
)]
pub async fn preview_voice(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let style =
        state
            .voice_styles
            .get(&id)
            .cloned()
            .ok_or_else(|| ApiError::NotFound {
                message: format!("voice {id} not found"),
                code: "VOICE_NOT_FOUND",
            })?;

    // Steps and speed come from config so that previewing after changing them
    // actually demonstrates the change — this button is what /config's TTS tab
    // points at for judging a lower step count by ear.
    let config = state.db.get_config().await?;

    // Pinned to the local backend on purpose: this button previews a
    // *Supertonic voice style*, which is what `id` names. Routing it through
    // the configured backend would make it synthesize with a cloud voice that
    // has nothing to do with the style being previewed.
    let out = state
        .tts
        .synthesize(
            &tts::Backend::Local,
            PREVIEW_TEXT.to_string(),
            "en".to_string(),
            style,
            config.tts_steps.max(1) as usize,
            config.tts_speed as f32,
        )
        .await?;

    let wav_bytes = encode_wav(&out.samples, out.sample_rate)?;

    Ok(([(header::CONTENT_TYPE, "audio/wav")], wav_bytes))
}

fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, ApiError> {
    let mut buf = Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut buf, spec)
        .map_err(|e| ApiError::Tts(tts::TtsError::Inference(e.to_string())))?;
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let val = (clamped * 32767.0) as i16;
        writer
            .write_sample(val)
            .map_err(|e| ApiError::Tts(tts::TtsError::Inference(e.to_string())))?;
    }
    writer
        .finalize()
        .map_err(|e| ApiError::Tts(tts::TtsError::Inference(e.to_string())))?;
    Ok(buf.into_inner())
}
