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
    /// Device the local text-to-speech engine actually loaded on. Reports
    /// `"cpu"` when a requested GPU load failed and fell back — worth
    /// surfacing because that fallback costs ~12x per sentence and is
    /// otherwise only visible in the startup log.
    pub tts_device: String,
    /// Set when [`Self::tts_device`] disagrees with what `/config` asked for,
    /// so a UI can explain the slowdown rather than leaving it a mystery.
    pub tts_degraded: bool,
    /// Whether the RAG embedding model is resident right now.
    ///
    /// It loads on the first knowledge-base query and is dropped again after
    /// `rag_idle_unload_seconds` unused, so unlike every other stage its
    /// ~450MB comes and goes during a run — the Memory tab would otherwise
    /// have no way to say whether that row is currently costing anything.
    pub rag_embedder_loaded: bool,
}

#[utoipa::path(
    get,
    path = "/api/health",
    tag = "system",
    responses((status = 200, description = "OK", body = Health))
)]
pub async fn get_health(State(state): State<AppState>) -> Json<Health> {
    // A failed config read must not fail the health check — assume the
    // configured device matches, so we only ever report degradation we are
    // sure about.
    let requested = state
        .db
        .get_config()
        .await
        .map(|c| c.tts_device)
        .unwrap_or_else(|_| state.tts_device_in_use.to_string());
    // The server cannot finish starting up without the LLM loaded (see main.rs),
    // so by the time this handler is reachable it's always true.
    Json(Health {
        status: "ok".to_string(),
        state: "idle_listening".to_string(),
        models_loaded: true,
        tts_device: state.tts_device_in_use.to_string(),
        tts_degraded: requested != state.tts_device_in_use,
        rag_embedder_loaded: state.embedder.is_loaded(),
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
