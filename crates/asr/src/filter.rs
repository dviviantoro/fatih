use std::sync::LazyLock;

use regex::Regex;

const NOISE_KEYWORDS: &str =
    "blank|silen|inaudible|click|music|noise|breath|cough|laugh|applause|typing|static";

static NOISE_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    let pattern = format!(
        r"(?i)(\[[^\[\]]*(?:{k})[^\[\]]*\]|\([^()]*(?:{k})[^()]*\)|\*\*[^*]*(?:{k})[^*]*\*\*)",
        k = NOISE_KEYWORDS
    );
    Regex::new(&pattern).expect("noise tag regex is valid")
});

/// Strips ASR noise/hallucination tags (`[BLANK_AUDIO]`, `(clicking)`, etc.)
/// per architecture.md §7. Returns `None` if fewer than 2 alphabetic
/// characters remain after stripping, signalling "no usable speech."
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
