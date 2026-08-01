use std::sync::LazyLock;

use regex::Regex;

// Deliberately NOT keyword-gated. whisper.cpp uses `[...]` / `(...)` /
// `**...**` exclusively as its own convention for non-speech annotations
// (sound effects, music, inaudible passages) — real transcribed speech never
// contains literal brackets. An earlier version matched only a fixed keyword
// list (blank/silence/click/etc.), which let any hallucinated tag outside
// that list — "(keyboard clacking)", "[BIRDS CHIRPING]", and endless other
// phrasings whisper invents — leak straight into the transcript. Matching
// the bracket/paren/asterisk structure itself, rather than guessing at
// wording, closes that gap for good instead of chasing one keyword at a time.
static NOISE_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\[[^\[\]]*\]|\([^()]*\)|\*\*[^*]*\*\*)").expect("noise tag regex is valid")
});

/// Strips ASR noise/hallucination tags (`[BLANK_AUDIO]`, `(clicking)`,
/// `(keyboard clacking)`, `[BIRDS CHIRPING]`, etc.) per architecture.md §7.
/// Returns `None` if fewer than 2 alphabetic characters remain after
/// stripping, signalling "no usable speech."
pub fn filter_transcript(raw: &str) -> Option<String> {
    let stripped = NOISE_TAG_RE.replace_all(raw, "");
    let cleaned = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    let alpha_count = cleaned.chars().filter(|c| c.is_alphabetic()).count();
    if alpha_count < 2 {
        None
    } else {
        Some(cleaned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_bracketed_noise_tag() {
        assert_eq!(filter_transcript("[BLANK_AUDIO]"), None);
    }

    #[test]
    fn strips_parenthetical_noise_tag() {
        assert_eq!(filter_transcript("(clicking)"), None);
    }

    #[test]
    fn strips_tags_outside_the_old_fixed_keyword_list() {
        // These previously leaked through because they don't contain
        // "click"/"noise"/etc. — the fix strips by structure, not wording.
        assert_eq!(filter_transcript("(keyboard clacking)"), None);
        assert_eq!(filter_transcript("[BIRDS CHIRPING]"), None);
        assert_eq!(filter_transcript("[dog barking]"), None);
        assert_eq!(filter_transcript("(door creaks open)"), None);
    }

    #[test]
    fn keeps_speech_mixed_with_leading_tag() {
        assert_eq!(
            filter_transcript("[BLANK_AUDIO] what time is it"),
            Some("what time is it".to_string())
        );
    }

    #[test]
    fn keeps_speech_mixed_with_trailing_tag() {
        assert_eq!(
            filter_transcript("turn off the lights (background noise)"),
            Some("turn off the lights".to_string())
        );
    }

    #[test]
    fn keeps_speech_mixed_with_previously_unmatched_tag() {
        assert_eq!(
            filter_transcript("what's the weather like (keyboard clacking)"),
            Some("what's the weather like".to_string())
        );
    }

    #[test]
    fn keeps_real_speech_untouched() {
        assert_eq!(
            filter_transcript("what's the weather today"),
            Some("what's the weather today".to_string())
        );
    }

    #[test]
    fn case_insensitive_and_double_asterisk_form() {
        assert_eq!(filter_transcript("**LAUGHING**"), None);
        assert_eq!(filter_transcript("[Silence]"), None);
    }

    #[test]
    fn pure_silence_or_punctuation_is_none() {
        assert_eq!(filter_transcript("..."), None);
        assert_eq!(filter_transcript(""), None);
    }
}
