//! The wire protocol between `robot-server` and the motion/expression
//! microcontroller.
//!
//! # Design
//!
//! **JSON Lines over serial**: one JSON object per line, `\n`-terminated, UTF-8.
//! Chosen over a packed binary format because the message rate is low (a
//! handful per conversational turn, not per millisecond), and being able to
//! read the link with `cat /dev/ttyUSB0` — or drive it by hand with `echo` —
//! is worth far more here than saving bytes. Every field is optional on the
//! firmware side except `cmd`, so a firmware that only implements *some*
//! commands is still conformant.
//!
//! ```text
//! host → mcu   {"cmd":"drive","vx":0.5,"vy":0.0,"omega":0.0,"ms":800}
//! mcu  → host  {"ok":true}
//! ```
//!
//! # Contract
//!
//! - **The host never blocks on a reply.** Acknowledgements are logged and
//!   otherwise ignored, so firmware that never answers still works. A robot
//!   that stops talking because its arm controller is wedged would be a much
//!   worse failure than a missed ack.
//! - **All motion commands are time-bounded** (`ms`). The firmware is
//!   expected to stop when the window expires. This is a deadman switch: if
//!   the host crashes mid-drive, the robot stops on its own rather than
//!   driving into a wall.
//! - **Velocities are normalized to −1.0..=1.0**, not physical units. The
//!   firmware owns the mapping to its own wheel geometry and PWM range,
//!   because only it knows them.
//! - **Angles are degrees**, joint-relative, firmware-clamped.
//!
//! Values arriving out of range are clamped host-side by
//! [`Command::sanitized`] before transmission, so firmware can trust its
//! inputs without duplicating validation.

use serde::{Deserialize, Serialize};

/// Emotional expression, rendered however the hardware can — LED face, servo
/// eyebrows, a screen. Deliberately a small closed set: the LLM has to be
/// able to pick one reliably, and an open-ended string would invite
/// hallucinated values the firmware has no case for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Emotion {
    Neutral,
    Happy,
    Sad,
    Curious,
    Surprised,
    Thinking,
    Confused,
    Excited,
}

impl Emotion {
    pub const ALL: &'static [Emotion] = &[
        Emotion::Neutral,
        Emotion::Happy,
        Emotion::Sad,
        Emotion::Curious,
        Emotion::Surprised,
        Emotion::Thinking,
        Emotion::Confused,
        Emotion::Excited,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Emotion::Neutral => "neutral",
            Emotion::Happy => "happy",
            Emotion::Sad => "sad",
            Emotion::Curious => "curious",
            Emotion::Surprised => "surprised",
            Emotion::Thinking => "thinking",
            Emotion::Confused => "confused",
            Emotion::Excited => "excited",
        }
    }

    /// Parses a name case-insensitively. Unknown names are rejected rather
    /// than defaulting, so a bad value surfaces instead of silently becoming
    /// a neutral face.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_lowercase();
        Emotion::ALL.iter().copied().find(|e| e.as_str() == s)
    }
}

/// Which arm a joint command targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub fn as_str(&self) -> &'static str {
        match self {
            Side::Left => "left",
            Side::Right => "right",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "left" | "l" => Some(Side::Left),
            "right" | "r" => Some(Side::Right),
            _ => None,
        }
    }
}

/// Longest a single motion command may run. A command that outlives this is
/// almost certainly a bug or a hallucinated value, and an unattended robot
/// executing it is a hazard.
pub const MAX_DURATION_MS: u32 = 5_000;
/// Shortest meaningful command — below this the mechanism cannot respond.
pub const MIN_DURATION_MS: u32 = 50;

/// One instruction for the microcontroller.
///
/// `#[serde(tag = "cmd")]` puts a discriminator in every frame, which is what
/// makes the protocol readable and lets firmware dispatch on one field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Command {
    /// Set the displayed emotion. Not time-bounded — an expression persists
    /// until replaced, unlike motion.
    Emotion { emotion: Emotion },

    /// Mecanum-wheel body motion. The three axes combine, which is the whole
    /// point of mecanum wheels: `vy` strafes sideways without turning.
    ///
    /// - `vx`: forward (+) / backward (−), −1.0..=1.0
    /// - `vy`: left (+) / right (−) strafe, −1.0..=1.0
    /// - `omega`: counter-clockwise (+) / clockwise (−) spin, −1.0..=1.0
    /// - `ms`: run for this long, then stop (deadman)
    Drive {
        vx: f32,
        vy: f32,
        omega: f32,
        ms: u32,
    },

    /// Shoulder joint — the upper arm segment.
    ///
    /// - `pitch`: raise (+) / lower (−), degrees
    /// - `roll`: outward (+) / inward (−), degrees
    UpperArm {
        side: Side,
        pitch: f32,
        roll: f32,
        ms: u32,
    },

    /// Elbow/wrist joint — the forearm segment.
    ///
    /// - `bend`: elbow flexion, degrees
    /// - `twist`: wrist rotation, degrees
    Forearm {
        side: Side,
        bend: f32,
        twist: f32,
        ms: u32,
    },

    /// Stop all motion immediately and hold position. Sent on shutdown and
    /// whenever a motion sequence is abandoned.
    Stop,

    /// Liveness probe. Firmware should answer with `{"ok":true}`.
    Ping,
}

/// Widest joint travel the host will ask for. Firmware clamps to its own
/// mechanical limits too — this only stops absurd values reaching the wire.
pub const MAX_ANGLE_DEG: f32 = 180.0;

fn clamp_unit(v: f32) -> f32 {
    if v.is_nan() {
        return 0.0;
    }
    v.clamp(-1.0, 1.0)
}

fn clamp_angle(v: f32) -> f32 {
    if v.is_nan() {
        return 0.0;
    }
    v.clamp(-MAX_ANGLE_DEG, MAX_ANGLE_DEG)
}

fn clamp_ms(ms: u32) -> u32 {
    ms.clamp(MIN_DURATION_MS, MAX_DURATION_MS)
}

impl Command {
    /// Returns a copy with every field forced into range.
    ///
    /// Applied to everything before transmission so the firmware can trust
    /// its inputs. This matters most for LLM-generated commands, where a
    /// hallucinated `"ms": 999999` or `"vx": 47` is entirely possible — NaN
    /// included, which is why each clamp checks for it explicitly rather than
    /// relying on `clamp` (which propagates NaN).
    pub fn sanitized(&self) -> Command {
        match *self {
            Command::Drive { vx, vy, omega, ms } => Command::Drive {
                vx: clamp_unit(vx),
                vy: clamp_unit(vy),
                omega: clamp_unit(omega),
                ms: clamp_ms(ms),
            },
            Command::UpperArm {
                side,
                pitch,
                roll,
                ms,
            } => Command::UpperArm {
                side,
                pitch: clamp_angle(pitch),
                roll: clamp_angle(roll),
                ms: clamp_ms(ms),
            },
            Command::Forearm {
                side,
                bend,
                twist,
                ms,
            } => Command::Forearm {
                side,
                bend: clamp_angle(bend),
                twist: clamp_angle(twist),
                ms: clamp_ms(ms),
            },
            ref other => other.clone(),
        }
    }

    /// Serializes to a single `\n`-terminated JSON line.
    pub fn to_line(&self) -> String {
        // The enum is plain data, so this cannot fail in practice; falling
        // back to a Stop frame keeps the signature infallible without a
        // panic, and stopping is the safe default if it ever did.
        match serde_json::to_string(self) {
            Ok(json) => format!("{json}\n"),
            Err(e) => {
                tracing::error!(error = %e, "failed to encode MCU command; sending stop instead");
                "{\"cmd\":\"stop\"}\n".to_string()
            }
        }
    }

    /// True for commands that move something, i.e. that a `Stop` cancels.
    pub fn is_motion(&self) -> bool {
        matches!(
            self,
            Command::Drive { .. } | Command::UpperArm { .. } | Command::Forearm { .. }
        )
    }
}

/// A reply line from the firmware. Everything is optional so a terse
/// `{"ok":true}` and a chatty status frame both parse.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Ack {
    #[serde(default)]
    pub ok: Option<bool>,
    #[serde(default)]
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_round_trip_through_json() {
        let cases = [
            Command::Emotion {
                emotion: Emotion::Happy,
            },
            Command::Drive {
                vx: 0.5,
                vy: -0.25,
                omega: 0.0,
                ms: 800,
            },
            Command::UpperArm {
                side: Side::Left,
                pitch: 45.0,
                roll: -10.0,
                ms: 600,
            },
            Command::Forearm {
                side: Side::Right,
                bend: 90.0,
                twist: 0.0,
                ms: 600,
            },
            Command::Stop,
            Command::Ping,
        ];
        for c in cases {
            let line = c.to_line();
            assert!(line.ends_with('\n'), "frames must be newline-terminated");
            let back: Command = serde_json::from_str(line.trim()).expect("round trip");
            assert_eq!(back, c);
        }
    }

    #[test]
    fn wire_format_is_the_documented_shape() {
        let line = Command::Drive {
            vx: 0.5,
            vy: 0.0,
            omega: 0.0,
            ms: 800,
        }
        .to_line();
        let v: serde_json::Value = serde_json::from_str(line.trim()).expect("json");
        assert_eq!(v["cmd"], "drive");
        assert_eq!(v["vx"], 0.5);
        assert_eq!(v["ms"], 800);
    }

    #[test]
    fn velocities_are_clamped_to_unit_range() {
        let c = Command::Drive {
            vx: 47.0,
            vy: -9.0,
            omega: 2.0,
            ms: 500,
        }
        .sanitized();
        assert_eq!(
            c,
            Command::Drive {
                vx: 1.0,
                vy: -1.0,
                omega: 1.0,
                ms: 500
            }
        );
    }

    /// A hallucinated duration must not leave the robot driving for 16
    /// minutes — the deadman only helps if the window is sane.
    #[test]
    fn durations_are_clamped_both_ways() {
        let long = Command::Drive {
            vx: 0.1,
            vy: 0.0,
            omega: 0.0,
            ms: 999_999,
        }
        .sanitized();
        let short = Command::Drive {
            vx: 0.1,
            vy: 0.0,
            omega: 0.0,
            ms: 1,
        }
        .sanitized();
        assert!(matches!(long, Command::Drive { ms, .. } if ms == MAX_DURATION_MS));
        assert!(matches!(short, Command::Drive { ms, .. } if ms == MIN_DURATION_MS));
    }

    /// `f32::clamp` propagates NaN, so this needs its own guard — a NaN
    /// reaching a motor controller is undefined behaviour in the physical
    /// sense.
    #[test]
    fn nan_becomes_zero_rather_than_propagating() {
        let c = Command::Drive {
            vx: f32::NAN,
            vy: f32::NAN,
            omega: f32::NAN,
            ms: 500,
        }
        .sanitized();
        assert_eq!(
            c,
            Command::Drive {
                vx: 0.0,
                vy: 0.0,
                omega: 0.0,
                ms: 500
            }
        );
    }

    #[test]
    fn angles_are_clamped() {
        let c = Command::UpperArm {
            side: Side::Left,
            pitch: 900.0,
            roll: -900.0,
            ms: 500,
        }
        .sanitized();
        assert!(matches!(c, Command::UpperArm { pitch, roll, .. }
            if pitch == MAX_ANGLE_DEG && roll == -MAX_ANGLE_DEG));
    }

    #[test]
    fn non_motion_commands_pass_through_sanitize_unchanged() {
        for c in [Command::Stop, Command::Ping] {
            assert_eq!(c.sanitized(), c);
        }
        assert!(!Command::Stop.is_motion());
        assert!(Command::Drive {
            vx: 0.0,
            vy: 0.0,
            omega: 0.0,
            ms: 100
        }
        .is_motion());
    }

    #[test]
    fn emotion_parsing_is_case_insensitive_and_rejects_unknown() {
        assert_eq!(Emotion::parse("Happy"), Some(Emotion::Happy));
        assert_eq!(Emotion::parse("  THINKING "), Some(Emotion::Thinking));
        assert_eq!(Emotion::parse("ecstatic"), None);
    }

    #[test]
    fn side_parsing_accepts_short_forms() {
        assert_eq!(Side::parse("L"), Some(Side::Left));
        assert_eq!(Side::parse("right"), Some(Side::Right));
        assert_eq!(Side::parse("middle"), None);
    }

    #[test]
    fn ack_parses_terse_and_error_forms() {
        let ok: Ack = serde_json::from_str(r#"{"ok":true}"#).expect("ok");
        assert_eq!(ok.ok, Some(true));
        let err: Ack = serde_json::from_str(r#"{"ok":false,"error":"servo stalled"}"#).expect("err");
        assert_eq!(err.error.as_deref(), Some("servo stalled"));
        // Unknown fields must not break parsing — firmware may send extras.
        let extra: Ack = serde_json::from_str(r#"{"ok":true,"temp":41}"#).expect("extra");
        assert_eq!(extra.ok, Some(true));
    }
}
