use axum::extract::State;
use axum::Json;
use serde::Serialize;
use utoipa::ToSchema;

use crate::state::AppState;

#[derive(Debug, Serialize, ToSchema)]
pub struct Health {
    pub status: String,
    pub state: String,
    pub models_loaded: bool,
}

#[utoipa::path(
    get,
    path = "/api/health",
    tag = "system",
    responses((status = 200, description = "OK", body = Health))
)]
pub async fn get_health(State(_state): State<AppState>) -> Json<Health> {
    // The server cannot finish starting up without the LLM loaded (see main.rs),
    // so by the time this handler is reachable it's always true.
    Json(Health {
        status: "ok".to_string(),
        state: "idle_listening".to_string(),
        models_loaded: true,
    })
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ServerInfo {
    /// Port the HTTPS listener (self-signed cert) is bound to — the browser
    /// mic page reads this to redirect itself from plain HTTP on a LAN IP
    /// (an insecure context where `getUserMedia` is unavailable) to HTTPS on
    /// the same host, without hardcoding the port client-side.
    pub tls_port: u16,
}

#[utoipa::path(
    get,
    path = "/api/server-info",
    tag = "system",
    responses((status = 200, description = "OK", body = ServerInfo))
)]
pub async fn get_server_info(State(state): State<AppState>) -> Json<ServerInfo> {
    Json(ServerInfo { tls_port: state.tls_port })
}

#[derive(Debug, Serialize, ToSchema)]
pub struct HandsFreeStatusBody {
    /// False when the physical mic/speaker loop never started or has died —
    /// e.g. no USB microphone plugged in, or `[audio] input_device` in
    /// config.toml doesn't match any device.
    pub running: bool,
    /// Why it stopped, when it isn't running.
    pub error: Option<String>,
    /// The configured device name filters, echoed back so the UI can show
    /// what it's trying to use (empty = system default).
    pub input_device: String,
    pub output_device: String,
}

#[utoipa::path(
    get,
    path = "/api/handsfree/status",
    tag = "system",
    responses((status = 200, description = "OK", body = HandsFreeStatusBody))
)]
pub async fn get_handsfree_status(State(state): State<AppState>) -> Json<HandsFreeStatusBody> {
    Json(HandsFreeStatusBody {
        running: state.handsfree.is_running(),
        error: state.handsfree.error(),
        input_device: state.handsfree.input_device.clone(),
        output_device: state.handsfree.output_device.clone(),
    })
}
