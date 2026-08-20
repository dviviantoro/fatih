//! Turning an assistant reply into robot motion.
//!
//! When `mcu_motion_from_llm` is on, the model may append a command block to
//! its answer:
//!
//! ```text
//! Sure, I'll come over there!
//! <robot>{"cmd":"emotion","emotion":"happy"}
//! {"cmd":"drive","vx":0.4,"vy":0,"omega":0,"ms":900}</robot>
//! ```
//!
//! # Why a tagged block rather than tool-calling
//!
//! The local llama.cpp path has no tool-call API, and the same prompt has to
//! work on both backends. A delimiter the model can emit as plain text is the
//! only mechanism available to both — and it degrades safely: a model that
//! ignores the instruction just produces a normal reply with no block.
//!
//! # Why it must be stripped, not just parsed
//!
//! The reply is spoken aloud. If the block survived into the text handed to
//! TTS, the robot would read JSON out loud. [`extract`] therefore returns the
//! cleaned text *and* the commands, and callers speak the former.
//!
//! Anything unparseable is dropped rather than guessed at, and every command
//! is clamped by `mcu::McuLink::send` before it reaches the wire.

use mcu::Command;

const OPEN: &str = "<robot>";
const CLOSE: &str = "</robot>";

/// The prompt fragment describing the block, appended to the system prompt
/// only while MCU motion is enabled.
///
/// Kept deliberately short: it rides on every single turn, and on this board
/// prompt length is latency. It also names a closed set of emotions, since an
/// open-ended one invites values the firmware has no case for.
pub const MOTION_PROMPT: &str = "\n\nYou control a physical robot. When movement or facial \
expression would genuinely help, append ONE block after your reply, exactly like this:\n\
<robot>{\"cmd\":\"emotion\",\"emotion\":\"happy\"}</robot>\n\
One JSON object per line inside the block. Available commands:\n\
- {\"cmd\":\"emotion\",\"emotion\":E} where E is neutral|happy|sad|curious|surprised|thinking|confused|excited\n\
- {\"cmd\":\"drive\",\"vx\":F,\"vy\":F,\"omega\":F,\"ms\":N} vx forward, vy strafe, omega turn, each -1..1; ms 50-5000\n\
- {\"cmd\":\"upper_arm\",\"side\":S,\"pitch\":D,\"roll\":D,\"ms\":N} and \
{\"cmd\":\"forearm\",\"side\":S,\"bend\":D,\"twist\":D,\"ms\":N} where S is left|right and D is degrees\n\
- {\"cmd\":\"stop\"}\n\
Never mention the block or its contents in your spoken reply. Omit it entirely when no movement \
is warranted, which is most of the time.";

/// Commands parsed out of a reply, plus the reply with the block removed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MotionIntent {
    /// The reply as it should be spoken — block removed, whitespace tidied.
    pub spoken_text: String,
    pub commands: Vec<Command>,
}

/// Splits a raw assistant reply into spoken text and robot commands.
///
/// Tolerates a missing closing tag (a reply truncated by the token cap), in
/// which case everything from `<robot>` on is treated as the block: leaving a
/// dangling `<robot>{"cmd"...` in the spoken text would be read aloud.
pub fn extract(raw: &str) -> MotionIntent {
    let Some(open_at) = raw.find(OPEN) else {
        return MotionIntent {
            spoken_text: raw.trim().to_string(),
            commands: Vec::new(),
        };
    };

    let after_open = open_at + OPEN.len();
    let (body, rest) = match raw[after_open..].find(CLOSE) {
        Some(rel) => (
            &raw[after_open..after_open + rel],
            &raw[after_open + rel + CLOSE.len()..],
        ),
        None => (&raw[after_open..], ""),
    };

    let mut spoken = String::with_capacity(raw.len());
    spoken.push_str(&raw[..open_at]);
    spoken.push_str(rest);

    let commands = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .filter_map(|line| match serde_json::from_str::<Command>(line) {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::debug!(line, error = %e, "ignoring unparseable robot command");
                None
            }
        })
        .collect();

    MotionIntent {
        spoken_text: spoken.split_whitespace().collect::<Vec<_>>().join(" "),
        commands,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mcu::{Emotion, Side};

    #[test]
    fn a_reply_with_no_block_is_untouched() {
        let out = extract("Hello there.");
        assert_eq!(out.spoken_text, "Hello there.");
        assert!(out.commands.is_empty());
    }

    /// The critical property: the robot must never read JSON out loud.
    #[test]
    fn the_block_is_stripped_from_spoken_text() {
        let out = extract(
            "Coming over!\n<robot>{\"cmd\":\"drive\",\"vx\":0.4,\"vy\":0,\"omega\":0,\"ms\":900}</robot>",
        );
        assert_eq!(out.spoken_text, "Coming over!");
        assert!(!out.spoken_text.contains("cmd"));
        assert!(!out.spoken_text.contains("robot>"));
        assert_eq!(out.commands.len(), 1);
    }

    #[test]
    fn multiple_commands_parse_in_order() {
        let out = extract(
            "Sure!\n<robot>\n{\"cmd\":\"emotion\",\"emotion\":\"happy\"}\n\
             {\"cmd\":\"forearm\",\"side\":\"left\",\"bend\":90,\"twist\":0,\"ms\":600}\n</robot>",
        );
        assert_eq!(out.spoken_text, "Sure!");
        assert_eq!(
            out.commands,
            vec![
                Command::Emotion {
                    emotion: Emotion::Happy
                },
                Command::Forearm {
                    side: Side::Left,
                    bend: 90.0,
                    twist: 0.0,
                    ms: 600
                },
            ]
        );
    }

    /// A reply cut off by the token cap can open the block and never close
    /// it. The half-written JSON still must not be spoken.
    #[test]
    fn an_unclosed_block_is_still_stripped() {
        let out = extract("On my way!\n<robot>{\"cmd\":\"drive\",\"vx\":0.4");
        assert_eq!(out.spoken_text, "On my way!");
        assert!(out.commands.is_empty(), "truncated JSON must not be executed");
    }

    #[test]
    fn text_after_the_block_is_kept() {
        let out = extract("Before. <robot>{\"cmd\":\"stop\"}</robot> After.");
        assert_eq!(out.spoken_text, "Before. After.");
        assert_eq!(out.commands, vec![Command::Stop]);
    }

    #[test]
    fn unparseable_lines_are_skipped_but_valid_ones_survive() {
        let out = extract(
            "Ok.\n<robot>\nnot json at all\n{\"cmd\":\"stop\"}\n{\"cmd\":\"nonexistent\"}\n</robot>",
        );
        assert_eq!(out.commands, vec![Command::Stop]);
    }

    #[test]
    fn an_empty_block_yields_no_commands_and_clean_text() {
        let out = extract("Just talking.<robot></robot>");
        assert_eq!(out.spoken_text, "Just talking.");
        assert!(out.commands.is_empty());
    }

    #[test]
    fn whitespace_around_a_stripped_block_is_collapsed() {
        let out = extract("Hi   there.\n\n<robot>{\"cmd\":\"stop\"}</robot>\n\n");
        assert_eq!(out.spoken_text, "Hi there.");
    }
}

/// Incrementally removes the `<robot>` block from a *streaming* reply.
///
/// Needed because TTS chunking happens as tokens arrive, long before the full
/// reply exists — by the time [`extract`] could run, the block would already
/// have been spoken. Tokens also split anywhere, so a trailing `"<rob"` has to
/// be withheld until it's known whether it becomes `<robot>` or ordinary text.
#[derive(Debug, Default)]
pub struct BlockFilter {
    /// Text seen but not yet released, because it might be a partial tag.
    pending: String,
    /// Once the block opens, everything after it is command data.
    in_block: bool,
}

impl BlockFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds one streamed piece; returns the text safe to speak now.
    pub fn push(&mut self, piece: &str) -> String {
        if self.in_block {
            return String::new();
        }
        self.pending.push_str(piece);

        if let Some(at) = self.pending.find(OPEN) {
            let out = self.pending[..at].to_string();
            self.in_block = true;
            self.pending.clear();
            return out;
        }

        // Hold back any suffix that could still grow into `<robot>`.
        let keep = longest_partial_tag_suffix(&self.pending);
        let split = self.pending.len() - keep;
        let out = self.pending[..split].to_string();
        self.pending = self.pending[split..].to_string();
        out
    }

    /// Any remaining safe text, once the stream ends. A withheld partial that
    /// never became a tag was ordinary text after all and must be spoken.
    pub fn flush(&mut self) -> String {
        if self.in_block {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `<robot>`.
fn longest_partial_tag_suffix(s: &str) -> usize {
    let max = OPEN.len() - 1;
    let upper = max.min(s.len());
    for len in (1..=upper).rev() {
        let start = s.len() - len;
        if !s.is_char_boundary(start) {
            continue;
        }
        if OPEN.starts_with(&s[start..]) {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    /// Feeds text one character at a time — the worst case for tag splitting.
    fn stream_char_by_char(text: &str) -> String {
        let mut f = BlockFilter::new();
        let mut out = String::new();
        for ch in text.chars() {
            out.push_str(&f.push(&ch.to_string()));
        }
        out.push_str(&f.flush());
        out
    }

    #[test]
    fn plain_text_streams_through_unchanged() {
        assert_eq!(stream_char_by_char("Hello there."), "Hello there.");
    }

    #[test]
    fn a_block_split_across_tokens_is_never_spoken() {
        let out = stream_char_by_char(
            "Coming!<robot>{\"cmd\":\"drive\",\"vx\":0.4,\"vy\":0,\"omega\":0,\"ms\":900}</robot>",
        );
        assert_eq!(out, "Coming!");
    }

    /// A `<` that never becomes `<robot>` is ordinary text and must survive.
    #[test]
    fn a_false_start_is_released_not_swallowed() {
        assert_eq!(stream_char_by_char("5 < 7 and 8 > 2"), "5 < 7 and 8 > 2");
        assert_eq!(stream_char_by_char("<rob"), "<rob");
        assert_eq!(stream_char_by_char("<rocket>"), "<rocket>");
    }

    #[test]
    fn chunked_pieces_match_char_by_char() {
        let mut f = BlockFilter::new();
        let mut out = String::new();
        for piece in ["Sure thing", "! <ro", "bot>{\"cmd\":\"stop\"}", "</robot>"] {
            out.push_str(&f.push(piece));
        }
        out.push_str(&f.flush());
        assert_eq!(out, "Sure thing! ");
    }

    #[test]
    fn multibyte_text_does_not_panic_on_boundaries() {
        assert_eq!(stream_char_by_char("Halo — apa kabar?"), "Halo — apa kabar?");
        assert_eq!(stream_char_by_char("日本語<robot>{}</robot>"), "日本語");
    }
}
