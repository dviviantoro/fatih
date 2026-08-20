use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use db::AppConfigUpdate;
use serde::Deserialize;
use utoipa::ToSchema;

use crate::error::ApiError;
use crate::state::AppState;
use crate::wakeword_models::{self, WakewordModelsList};
use crate::wakeword_train::WakewordTrainingStatus;

#[derive(Debug, Deserialize, ToSchema)]
pub struct RetrainRequest {
    /// The phrase to synthesize training data for and train a classifier
    /// on — typically `/config`'s current "Wake phrase" field value, not
    /// necessarily saved to `AppConfig.wake_phrase` yet.
    pub phrase: String,
}

#[utoipa::path(
    post,
    path = "/api/wakeword/retrain",
    tag = "wakeword",
    request_body = RetrainRequest,
    responses(
        (status = 202, description = "Training started", body = WakewordTrainingStatus),
        (status = 409, description = "A training job is already running", body = WakewordTrainingStatus),
        (status = 400, description = "Missing/empty phrase")
    )
)]
pub async fn start_retrain(
    State(state): State<AppState>,
    Json(req): Json<RetrainRequest>,
) -> Result<(StatusCode, Json<WakewordTrainingStatus>), ApiError> {
    let phrase = req.phrase.trim().to_string();
    if phrase.is_empty() {
        return Err(ApiError::BadRequest("phrase must not be empty".to_string()));
    }
    let started = state.wakeword_trainer.start(phrase).await;
    let status = state.wakeword_trainer.status().await;
    let code = if started {
        StatusCode::ACCEPTED
    } else {
        StatusCode::CONFLICT
    };
    Ok((code, Json(status)))
}

#[utoipa::path(
    get,
    path = "/api/wakeword/retrain",
    tag = "wakeword",
    responses((status = 200, description = "Current/last training job status", body = WakewordTrainingStatus))
)]
pub async fn get_retrain_status(State(state): State<AppState>) -> Json<WakewordTrainingStatus> {
    Json(state.wakeword_trainer.status().await)
}

#[utoipa::path(
    get,
    path = "/api/wakeword/models",
    tag = "wakeword",
    responses((status = 200, description = "Trained wake-word models, plus which is running/staged", body = WakewordModelsList))
)]
pub async fn list_models(
    State(state): State<AppState>,
) -> Result<Json<WakewordModelsList>, ApiError> {
    let list = wakeword_models::list_models(
        &state.models.wakeword_model_dir,
        &state.models.wakeword_classifier_filename,
    )?;
    Ok(Json(list))
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct ActivateModelRequest {
    pub filename: String,
}

#[utoipa::path(
    post,
    path = "/api/wakeword/activate",
    tag = "wakeword",
    request_body = ActivateModelRequest,
    responses(
        (status = 200, description = "Staged in config.toml; restart robot-server to activate", body = WakewordModelsList),
        (status = 404, description = "No such trained model")
    )
)]
pub async fn activate_model(
    State(state): State<AppState>,
    Json(req): Json<ActivateModelRequest>,
) -> Result<Json<WakewordModelsList>, ApiError> {
    wakeword_models::activate_model(&state.models.wakeword_model_dir, &req.filename)?;

    // Keep the fuzzy ASR-backup matcher (AppConfig.wake_phrase) in sync with
    // whichever model was just staged, so both wake paths agree on the same
    // phrase by default — see CLAUDE.md's note on the two paths' relationship.
    let list = wakeword_models::list_models(
        &state.models.wakeword_model_dir,
        &state.models.wakeword_classifier_filename,
    )?;
    if let Some(model) = list.models.iter().find(|m| m.filename == req.filename) {
        state
            .db
            .update_config(AppConfigUpdate {
                wake_phrase: Some(model.phrase.clone()),
                ..Default::default()
            })
            .await?;
    }

    let list = wakeword_models::list_models(
        &state.models.wakeword_model_dir,
        &state.models.wakeword_classifier_filename,
    )?;
    Ok(Json(list))
}
