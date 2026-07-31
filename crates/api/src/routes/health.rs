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
