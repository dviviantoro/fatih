use axum::extract::State;
use axum::Json;

use crate::error::ApiError;
use crate::state::AppState;
use crate::system_stats::SystemStats;

/// Current CPU / GPU / memory / thermal / power readings plus per-process
/// memory for `robot-server` and its `whisper-server` subprocess — the data
/// behind the `/monitor` page.
///
/// Returns whatever the background sampler last collected (once a second),
/// so polling this faster than that returns the same snapshot rather than
/// doing more work. Fields the running kernel doesn't expose come back as
/// `null` or an empty list instead of failing the whole request.
#[utoipa::path(
    get,
    path = "/api/system",
    tag = "system",
    responses((status = 200, description = "Latest resource snapshot", body = SystemStats))
)]
pub async fn get_system_stats(State(state): State<AppState>) -> Result<Json<SystemStats>, ApiError> {
    Ok(Json(state.system_monitor.snapshot().await))
}
