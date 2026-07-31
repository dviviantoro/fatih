use axum::extract::State;
use axum::Json;
use db::{AppConfig, AppConfigUpdate};

use crate::error::ApiError;
use crate::state::AppState;

#[utoipa::path(
    get,
    path = "/api/config",
    tag = "config",
    responses((status = 200, description = "OK", body = AppConfig))
)]
pub async fn get_config(State(state): State<AppState>) -> Result<Json<AppConfig>, ApiError> {
    Ok(Json(state.db.get_config().await?))
}

#[utoipa::path(
    put,
    path = "/api/config",
    tag = "config",
    request_body = AppConfigUpdate,
    responses((status = 200, description = "OK, returns full updated config", body = AppConfig))
)]
pub async fn update_config(
    State(state): State<AppState>,
    Json(update): Json<AppConfigUpdate>,
) -> Result<Json<AppConfig>, ApiError> {
    Ok(Json(state.db.update_config(update).await?))
}
