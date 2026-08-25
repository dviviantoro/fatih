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

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RestartResponse {
    pub restarting: bool,
    pub message: String,
}

/// Restarts `robot-server` in place, so a setting that isn't hot-reloadable
/// (a model path, a compute device, the context window) takes effect without
/// anyone shelling into the robot.
///
/// Implemented as `execve` of our own binary rather than exit-and-be-restarted,
/// because nothing supervises this process — `run.sh` ends in `exec
/// target/release/robot-server`, so an exit is just an exit. Re-exec keeps the
/// PID and the original argv, and the kernel discards the old image, which is
/// what actually frees the ~4GB of models and every CUDA context.
///
/// Two things have to happen first, in this order:
///
/// 1. **Kill `whisper-server`.** It is guarded by `PR_SET_PDEATHSIG`, which
///    fires when the *parent dies* — and re-exec keeps the same PID, so the
///    parent never dies and the child would survive into the new image still
///    holding port 8090. The new process would then fail to start ASR. `exec`
///    also skips destructors, so `kill_on_drop` never runs either. It has to
///    be killed explicitly.
/// 2. **Reply before exec'ing**, or the browser sees a dropped connection
///    rather than a confirmation. The response is returned immediately and the
///    re-exec happens on a short timer behind it.
#[utoipa::path(
    post,
    path = "/api/system/restart",
    tag = "system",
    responses((status = 200, description = "Restart scheduled", body = RestartResponse))
)]
pub async fn restart_server(State(state): State<AppState>) -> Result<Json<RestartResponse>, ApiError> {
    let asr_pid = state.asr.local().subprocess_pid();
    tracing::warn!(?asr_pid, "restart requested via /api/system/restart — re-exec'ing");

    tokio::spawn(async move {
        // Long enough for the HTTP response to be flushed to the client.
        tokio::time::sleep(std::time::Duration::from_millis(400)).await;

        if let Some(pid) = asr_pid {
            // SIGKILL, not SIGTERM: whisper-server has no shutdown handling to
            // wait for, and a lingering one holding port 8090 is exactly the
            // failure this is preventing.
            #[cfg(target_os = "linux")]
            unsafe {
                libc::kill(pid as i32, libc::SIGKILL);
                // Reap it, or it stays a zombie *through* the exec: `exec`
                // destroys the tokio `Child` that would otherwise have
                // collected the exit status, and tokio only reaps a child
                // something is actively polling. The memory is already freed
                // either way — a zombie holds none — but without this each
                // restart leaves another `<defunct>` entry behind, which shows
                // up in `/monitor`'s process list and never clears until the
                // server exits for real.
                let mut status: libc::c_int = 0;
                libc::waitpid(pid as i32, &mut status, 0);
            }
            // Give the port a moment to be released before the new image
            // tries to bind it.
            tokio::time::sleep(std::time::Duration::from_millis(600)).await;
        }

        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                tracing::error!(error = %e, "restart failed: cannot resolve own executable");
                return;
            }
        };
        let args: Vec<String> = std::env::args().skip(1).collect();
        tracing::warn!(exe = %exe.display(), ?args, "re-exec now");

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // `exec` only returns if it failed; on success this process image
            // is already gone.
            let err = std::process::Command::new(&exe).args(&args).exec();
            tracing::error!(error = %err, "re-exec failed — the server is still running the old image");
        }
    });

    Ok(Json(RestartResponse {
        restarting: true,
        message: "Restarting — this page will reconnect automatically.".to_string(),
    }))
}
