//! Fuzzy matching of the spoken wake phrase against an ASR transcript.
//!
//! The ONNX wake-word head (`fatih_v1.onnx`) is fast and runs on every audio
//! frame, but it was trained purely on synthesized speech and does not
//! reliably fire for every real voice or pronunciation. This module backs the
//! second, slower-but-far-more-forgiving wake path: once the VAD has captured
//! a complete utterance, we transcribe it and check whether it *starts with*
//! something that sounds like "fatih" — catching "fatih", "hello fatih",
//! "fatik", "fateh", "hey fateh", and friends, which the ONNX head alone
//! misses.
//!
//! Matching is deliberately loose (edit distance ≤ 2 on a 5-letter target),
//! because a missed wake is far more annoying than an occasional spurious
//! one: a false wake just makes the robot say "Yes bos!" and then time out.

/// The wake word, normalized. Everything is compared against this.
const WAKE_TARGET: &str = "fatih";

/// Maximum Levenshtein distance from [`WAKE_TARGET`] for a token to count as
/// the wake word. 2 on a 5-letter word accepts "fatik"/"fateh"/"fati"/"fatiha"
/// (and "faith"/"fatty"), rejects "father"/"family"/"fatigue".
const MAX_EDIT_DISTANCE: usize = 2;

/// Tokens shorter than this can't match, regardless of edit distance —
/// without it, distance ≤ 2 would accept nearly any 3-letter word ("the",
/// "fat", "it"), waking on ordinary conversation.
const MIN_TOKEN_LEN: usize = 4;

/// Greetings that may precede the wake word ("hello fatih"). Anything else
/// before the wake word means this wasn't addressed to the robot.
const LEADING_FILLERS: &[&str] = &[
    "hello", "helo", "hallo", "halo", "hai", "hi", "hey", "hei", "hey", "ok", "oke", "okay", "yo",
    "eh", "woi", "hei",
];

/// A successful wake match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeMatch {
    /// Whatever the user said *after* the wake word, verbatim from the
    /// transcript — empty if they only said the wake word. When non-empty
    /// this is treated as the question itself, so "fatih, who is Ada?" is
    /// answered in one turn instead of making the user repeat themselves.
    pub remainder: String,
}

/// Lowercases and strips everything that isn't a letter or digit, so
/// "Fatih," and "fatih" compare equal.
fn normalize_token(token: &str) -> String {
    token
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Standard iterative Levenshtein distance (two-row variant).
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }

    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];

    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(curr[j] + 1);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// True if `token` (already normalized) is close enough to the wake word.
fn is_wake_token(token: &str) -> bool {
    token.len() >= MIN_TOKEN_LEN && edit_distance(token, WAKE_TARGET) <= MAX_EDIT_DISTANCE
}

/// Looks for the wake word near the start of `transcript`.
///
/// Returns `None` if the wake word isn't present, or if it appears only
/// after real content (so "I told him the fatih robot is nice" doesn't wake
/// — the wake word must be the address, not an aside). Everything after the
/// wake word is returned as [`WakeMatch::remainder`].
pub fn match_wake_phrase(transcript: &str) -> Option<WakeMatch> {
    let words: Vec<&str> = transcript.split_whitespace().collect();

    for (i, word) in words.iter().enumerate() {
        let norm = normalize_token(word);
        if norm.is_empty() {
            continue;
        }

        if is_wake_token(&norm) {
            // Only a greeting may precede the wake word.
            let preceded_only_by_fillers = words[..i].iter().all(|w| {
                let n = normalize_token(w);
                n.is_empty() || LEADING_FILLERS.contains(&n.as_str())
            });
            if !preceded_only_by_fillers {
                return None;
            }

            let remainder = words[i + 1..].join(" ");
            // Strip leading punctuation left over from "fatih, who is ...".
            let remainder = remainder
                .trim_start_matches(|c: char| !c.is_alphanumeric())
                .trim()
                .to_string();
            return Some(WakeMatch { remainder });
        }

        // A non-filler, non-wake word before the wake word means this
        // utterance wasn't addressed to the robot.
        if !LEADING_FILLERS.contains(&norm.as_str()) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remainder_of(s: &str) -> Option<String> {
        match_wake_phrase(s).map(|m| m.remainder)
    }

    #[test]
    fn matches_bare_wake_word() {
        assert_eq!(remainder_of("fatih"), Some(String::new()));
        assert_eq!(remainder_of("Fatih."), Some(String::new()));
        assert_eq!(remainder_of("  FATIH  "), Some(String::new()));
    }

    #[test]
    fn matches_common_mispronunciations() {
        for variant in ["fatik", "fateh", "fati", "fatiha", "faith", "fatty", "patih"] {
            assert!(
                match_wake_phrase(variant).is_some(),
                "expected {variant} to be accepted as the wake word"
            );
        }
    }

    #[test]
    fn matches_with_leading_greeting() {
        assert_eq!(remainder_of("hello fatih"), Some(String::new()));
        assert_eq!(remainder_of("hey Fatih!"), Some(String::new()));
        assert_eq!(remainder_of("halo fatik"), Some(String::new()));
    }

    #[test]
    fn captures_question_after_wake_word() {
        assert_eq!(
            remainder_of("Hello Fatih, who is Anang Rikza Masyhadi?"),
            Some("who is Anang Rikza Masyhadi?".to_string())
        );
        assert_eq!(
            remainder_of("fatih what is the weather"),
            Some("what is the weather".to_string())
        );
    }

    #[test]
    fn rejects_unrelated_speech() {
        assert_eq!(remainder_of("what is the weather today"), None);
        assert_eq!(remainder_of("the cat sat on the mat"), None);
        assert_eq!(remainder_of(""), None);
    }

    #[test]
    fn rejects_words_that_are_merely_similar_but_too_far() {
        for word in ["father", "family", "fatigue", "fantastic"] {
            assert_eq!(remainder_of(word), None, "{word} should not wake");
        }
    }

    #[test]
    fn rejects_wake_word_buried_mid_sentence() {
        // Mentioning the robot in passing shouldn't hijack the conversation.
        assert_eq!(remainder_of("I told him the fatih robot is nice"), None);
    }

    #[test]
    fn short_tokens_never_match() {
        assert_eq!(remainder_of("fat"), None);
        assert_eq!(remainder_of("it"), None);
    }
}
