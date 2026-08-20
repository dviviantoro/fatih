//! Endpoints backing `/config`'s Microcontroller section: serial-port
//! discovery and a movement self-test.

use axum::extract::State;
use axum::Json;
use serde::Serialize;
use utoipa::ToSchema;

use crate::error::ApiError;
use crate::state::AppState;

#[derive(Debug, Serialize, ToSchema)]
pub struct McuPorts {
    /// Serial devices detected on this machine. Empty is normal — nothing may
    /// be plugged in — so the field also accepts a typed path.
    pub ports: Vec<String>,
}

/// Lists serial ports the controller might be on.
#[utoipa::path(
    get,
    path = "/api/mcu/ports",
    tag = "mcu",
    responses((status = 200, description = "Detected serial ports", body = McuPorts))
)]
pub async fn list_ports() -> Json<McuPorts> {
    Json(McuPorts {
        ports: mcu::available_ports(),
    })
}

#[derive(Debug, Serialize, ToSchema)]
pub struct McuTestResponse {
    pub ok: bool,
    pub message: String,
    /// Frames the simulated transport recorded, so the wiring is visible even
    /// with no hardware attached.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<Vec<String>>,
}

/// Sends a short, deliberately harmless movement sequence.
///
/// Chosen to be safe on a robot that may be sitting on a desk: a facial
/// expression, one brief low-speed nudge, then an explicit stop. Nothing here
/// moves an arm, since an arm sweeping into something is the easiest way to
/// break hardware during a smoke test.
#[utoipa::path(
    post,
    path = "/api/mcu/test",
    tag = "mcu",
    responses((status = 200, description = "Test outcome", body = McuTestResponse))
)]
pub async fn test_movement(State(state): State<AppState>) -> Result<Json<McuTestResponse>, ApiError> {
    let Some(link) = state.mcu.as_ref() else {
        return Ok(Json(McuTestResponse {
            ok: false,
            message: "No controller connected. Set a mode and restart robot-server.".to_string(),
            frames: None,
        }));
    };

    link.send(mcu::Command::Emotion {
        emotion: mcu::Emotion::Happy,
    });
    link.send(mcu::Command::Drive {
        vx: 0.2,
        vy: 0.0,
        omega: 0.0,
        ms: 400,
    });
    link.send(mcu::Command::Stop);
    link.send(mcu::Command::Emotion {
        emotion: mcu::Emotion::Neutral,
    });

    // The queue is drained by a background task; give it a moment so the
    // simulated log reflects the whole sequence in the response.
    tokio::time::sleep(std::time::Duration::from_millis(120)).await;

    let simulated = link.is_simulated();
    Ok(Json(McuTestResponse {
        ok: true,
        message: if simulated {
            "Sent (simulated) — frames below. No hardware was driven.".to_string()
        } else {
            "Sent: happy face, short nudge forward, stop.".to_string()
        },
        frames: link.simulated_log(),
    }))
}
