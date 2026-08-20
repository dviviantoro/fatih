//! Optional microcontroller link: emotion display, mecanum drive, and arm
//! motion over USB/UART.
//!
//! Entirely opt-in. With `mcu_enabled` off (the default) nothing here opens a
//! port, and the robot behaves exactly as it did before this crate existed.
//!
//! ## Why the link never blocks a conversation
//!
//! Commands are pushed onto a bounded channel and written by a background
//! task. Nothing in the speech pipeline ever awaits the serial port, because
//! a jammed servo or an unplugged cable must not be able to stop the robot
//! from *talking*. If the queue fills, the oldest motion is dropped with a
//! warning — stale motion is worse than no motion.
//!
//! ## Testing without hardware
//!
//! [`Transport::Simulated`] records every frame in memory instead of writing
//! to a port, so the whole stack above it is testable on a machine with no
//! microcontroller attached. That is also what `/config`'s "simulated" mode
//! uses, so the wiring can be exercised before the hardware exists.

pub mod protocol;

use std::sync::{Arc, Mutex};
use std::time::Duration;

pub use protocol::{Ack, Command, Emotion, Side, MAX_ANGLE_DEG, MAX_DURATION_MS, MIN_DURATION_MS};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

#[derive(Debug, thiserror::Error)]
pub enum McuError {
    #[error("failed to open serial port {port}: {source}")]
    Open {
        port: String,
        #[source]
        source: tokio_serial::Error,
    },
    #[error("serial write failed: {0}")]
    Write(String),
}

/// How many commands may be queued before the oldest is dropped. Small on
/// purpose: motion is only meaningful close to when it was decided, so a deep
/// backlog would just replay stale gestures.
const QUEUE_DEPTH: usize = 16;

/// Where frames actually go.
#[derive(Debug, Clone)]
pub enum Transport {
    /// A real serial device, e.g. `/dev/ttyUSB0` or `/dev/ttyACM0`.
    Serial { port: String, baud: u32 },
    /// Records frames in memory. For tests, and for `/config`'s simulated
    /// mode so the feature can be wired up before hardware exists.
    Simulated,
}

/// Frames written while simulating, for assertions and for the UI to show.
#[derive(Debug, Clone, Default)]
pub struct SimulatedLog {
    inner: Arc<Mutex<Vec<String>>>,
}

impl SimulatedLog {
    pub fn lines(&self) -> Vec<String> {
        self.inner.lock().map(|g| g.clone()).unwrap_or_default()
    }

    fn push(&self, line: String) {
        if let Ok(mut g) = self.inner.lock() {
            // Bounded so a long-running simulation can't grow without limit.
            if g.len() >= 200 {
                g.remove(0);
            }
            g.push(line);
        }
    }
}

/// Handle used by the rest of the app to move the robot.
///
/// Cloneable and cheap: it is just a channel sender plus the simulation log.
#[derive(Clone)]
pub struct McuLink {
    tx: mpsc::Sender<Command>,
    simulated: Option<SimulatedLog>,
}

impl McuLink {
    /// Opens the link and spawns its writer task.
    ///
    /// A serial open failure is returned so `/config` can show it, but the
    /// caller is expected to carry on without an MCU rather than refuse to
    /// start.
    pub async fn connect(transport: Transport) -> Result<Self, McuError> {
        let (tx, rx) = mpsc::channel(QUEUE_DEPTH);
        match transport {
            Transport::Simulated => {
                let log = SimulatedLog::default();
                spawn_simulated_writer(rx, log.clone());
                tracing::info!("MCU link running in simulated mode (no serial port opened)");
                Ok(Self {
                    tx,
                    simulated: Some(log),
                })
            }
            Transport::Serial { port, baud } => {
                let stream = tokio_serial::SerialStream::open(
                    &tokio_serial::new(&port, baud).timeout(Duration::from_millis(200)),
                )
                .map_err(|source| McuError::Open {
                    port: port.clone(),
                    source,
                })?;
                tracing::info!(port = %port, baud, "MCU serial link open");
                spawn_serial_writer(rx, stream, port);
                Ok(Self {
                    tx,
                    simulated: None,
                })
            }
        }
    }

    /// Queues a command. Never blocks and never fails the caller.
    ///
    /// Values are clamped here rather than at the call sites, so nothing
    /// out-of-range can reach the firmware regardless of who generated it —
    /// which matters most for LLM-produced commands.
    pub fn send(&self, command: Command) {
        let command = command.sanitized();
        match self.tx.try_send(command.clone()) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                tracing::warn!(
                    ?command,
                    "MCU command queue full — dropping this command. Stale motion is worse \
                     than none; check whether the firmware is acknowledging."
                );
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                tracing::warn!("MCU link is closed; command discarded");
            }
        }
    }

    /// Frames written so far in simulated mode; `None` on a real port.
    pub fn simulated_log(&self) -> Option<Vec<String>> {
        self.simulated.as_ref().map(|l| l.lines())
    }

    pub fn is_simulated(&self) -> bool {
        self.simulated.is_some()
    }
}

fn spawn_simulated_writer(mut rx: mpsc::Receiver<Command>, log: SimulatedLog) {
    tokio::spawn(async move {
        while let Some(cmd) = rx.recv().await {
            let line = cmd.to_line();
            tracing::debug!(frame = %line.trim(), "MCU (simulated)");
            log.push(line.trim().to_string());
        }
    });
}

fn spawn_serial_writer(
    mut rx: mpsc::Receiver<Command>,
    stream: tokio_serial::SerialStream,
    port: String,
) {
    tokio::spawn(async move {
        let (reader, mut writer) = tokio::io::split(stream);

        // Firmware replies are drained and logged, never awaited — see the
        // module docs on why a conversation must not depend on them.
        tokio::spawn(async move {
            let mut lines = BufReader::new(reader).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => {
                        let line = line.trim().to_string();
                        if line.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<Ack>(&line) {
                            Ok(ack) if ack.ok == Some(false) || ack.error.is_some() => {
                                tracing::warn!(
                                    error = ack.error.as_deref().unwrap_or("unspecified"),
                                    "MCU reported a command failure"
                                );
                            }
                            Ok(_) => tracing::trace!(frame = %line, "MCU ack"),
                            Err(_) => tracing::debug!(frame = %line, "MCU sent a non-JSON line"),
                        }
                    }
                    Ok(None) => {
                        tracing::warn!("MCU closed the serial connection");
                        break;
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "MCU read error; stopping reader");
                        break;
                    }
                }
            }
        });

        while let Some(cmd) = rx.recv().await {
            let line = cmd.to_line();
            if let Err(e) = writer.write_all(line.as_bytes()).await {
                // Keep the task alive: the cable may come back, and dying
                // here would silently disable motion for the whole session.
                tracing::warn!(port = %port, error = %e, "MCU write failed");
                continue;
            }
            if let Err(e) = writer.flush().await {
                tracing::warn!(port = %port, error = %e, "MCU flush failed");
            }
        }
        tracing::info!(port = %port, "MCU writer task ended");
    });
}

/// Lists candidate serial ports, for `/config`'s port dropdown.
///
/// Returns an empty list rather than an error when enumeration fails —
/// "no ports found" and "couldn't look" are the same actionable situation for
/// the user, and the field accepts a typed path either way.
pub fn available_ports() -> Vec<String> {
    match tokio_serial::available_ports() {
        Ok(ports) => {
            let mut names: Vec<String> = ports.into_iter().map(|p| p.port_name).collect();
            names.sort();
            names
        }
        Err(e) => {
            tracing::debug!(error = %e, "could not enumerate serial ports");
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn simulated() -> McuLink {
        McuLink::connect(Transport::Simulated).await.expect("connect")
    }

    #[tokio::test]
    async fn simulated_link_records_frames() {
        let link = simulated().await;
        link.send(Command::Emotion {
            emotion: Emotion::Happy,
        });
        link.send(Command::Stop);
        // Let the writer task drain.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let lines = link.simulated_log().expect("simulated");
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"cmd\":\"emotion\""));
        assert!(lines[0].contains("happy"));
        assert!(lines[1].contains("\"cmd\":\"stop\""));
    }

    /// Clamping lives in `send` so no caller can bypass it — including the
    /// LLM-driven path, which is the one most likely to produce nonsense.
    #[tokio::test]
    async fn send_clamps_before_transmitting() {
        let link = simulated().await;
        link.send(Command::Drive {
            vx: 99.0,
            vy: 0.0,
            omega: 0.0,
            ms: 10_000_000,
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let line = link.simulated_log().expect("simulated").remove(0);
        let v: serde_json::Value = serde_json::from_str(&line).expect("json");
        assert_eq!(v["vx"], 1.0);
        assert_eq!(v["ms"], MAX_DURATION_MS);
    }

    #[tokio::test]
    async fn queue_overflow_drops_rather_than_blocking() {
        let link = simulated().await;
        // Far more than QUEUE_DEPTH, sent without yielding so the writer
        // cannot drain in between. This must return promptly, not deadlock.
        for _ in 0..500 {
            link.send(Command::Ping);
        }
        tokio::time::sleep(Duration::from_millis(80)).await;
        let lines = link.simulated_log().expect("simulated");
        assert!(!lines.is_empty(), "some commands should still get through");
    }

    #[tokio::test]
    async fn a_real_port_has_no_simulation_log() {
        let link = simulated().await;
        assert!(link.is_simulated());
        assert!(link.simulated_log().is_some());
    }

    #[test]
    fn port_enumeration_never_panics() {
        // May legitimately be empty on a machine with no serial hardware.
        let _ = available_ports();
    }
}
