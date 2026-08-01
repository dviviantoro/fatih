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
//! Matching is deliberately loose — raw edit distance ≤ 2, plus a phonetic
//! skeleton comparison — because a missed wake is far more annoying than an
//! occasional spurious one: a false wake just makes the robot say "Yes
//! bos!" and then time out.

/// The wake word, normalized. Everything is compared against this.
const WAKE_TARGET: &str = "fatih";

/// Maximum Levenshtein distance from [`WAKE_TARGET`] on the *raw* spelling.
/// 2 on a 5-letter word accepts "fatik"/"fateh"/"fati"/"fatiha"/"fatty".
const MAX_EDIT_DISTANCE: usize = 2;

/// Maximum distance on the *phonetic skeleton* (see [`phonetic_skeleton`]).
/// Kept tight at 1 because the skeleton has already collapsed away most of
/// the variation, so anything further is a genuinely different word.
const MAX_PHONETIC_DISTANCE: usize = 1;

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

/// Collapses a word to a coarse phonetic skeleton, so spellings that *sound*
/// alike compare equal even when their letters don't.
///
/// This exists because ASR spelling of a non-English name is wildly
/// unstable: the same recording of "fatih" comes back as "Farty", "Fateh",
/// "Fatty", "Patih", … Plain edit distance rejects "farty" (distance 3) even
/// though it is obviously the same utterance, so the raw-spelling check
/// alone left the robot ignoring real wake attempts.
///
/// The mapping merges sounds ASR most often swaps:
/// - vowels all become `a` (vowel quality is the least reliable part)
/// - `p`/`v`/`f` → `f` (labials)
/// - `t`/`d` → `t`, `k`/`g`/`c`/`q` → `k` (voiced/unvoiced pairs)
/// - `h` is dropped (frequently silent or hallucinated)
/// - runs of the same letter collapse ("fatty" → "faty")
fn phonetic_skeleton(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    for c in token.chars() {
        let mapped = match c {
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => 'a',
            'p' | 'v' | 'f' => 'f',
            't' | 'd' => 't',
            'k' | 'g' | 'c' | 'q' | 'x' => 'k',
            's' | 'z' => 's',
            'm' | 'n' => 'n',
            'h' => continue,
            other => other,
        };
        if out.chars().last() != Some(mapped) {
            out.push(mapped);
        }
    }
    out
}

/// True if `token` (already normalized) is close enough to the wake word,
/// by raw spelling or by phonetic skeleton.
fn is_wake_token(token: &str) -> bool {
    if token.len() < MIN_TOKEN_LEN {
        return false;
    }
    if edit_distance(token, WAKE_TARGET) <= MAX_EDIT_DISTANCE {
        return true;
    }
    let skeleton = phonetic_skeleton(token);
    let target = phonetic_skeleton(WAKE_TARGET);
    // Guard on length as well as distance: a skeleton shorter than the
    // target's can sit within distance 1 purely by being short ("what" →
    // "wat" vs "fata"), which waking on the word "what" made very obvious.
    if skeleton.len() < target.len() {
        return false;
    }
    edit_distance(&skeleton, &target) <= MAX_PHONETIC_DISTANCE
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

        // ASR sometimes splits the name across two tokens ("Fa tih", "Fat
        // he"), so try this word alone and also glued to the next one.
        let glued = words
            .get(i + 1)
            .map(|next| format!("{norm}{}", normalize_token(next)));
        let matched_len = if is_wake_token(&norm) {
            Some(1)
        } else if glued.as_deref().is_some_and(is_wake_token) {
            Some(2)
        } else {
            None
        };

        if let Some(consumed) = matched_len {
            // Only a greeting may precede the wake word.
            let preceded_only_by_fillers = words[..i].iter().all(|w| {
                let n = normalize_token(w);
                n.is_empty() || LEADING_FILLERS.contains(&n.as_str())
            });
            if !preceded_only_by_fillers {
                return None;
            }

            let remainder = words[i + consumed..].join(" ");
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
        // "farty" is not hypothetical: it is what whisper.cpp actually
        // returned for the project's own held-out "fatih" recording, and
        // plain edit distance (3) rejected it before the phonetic skeleton
        // was added.
        for variant in [
            "fatik", "fateh", "fati", "fatiha", "faith", "fatty", "patih", "farty", "fardi",
            "vatih", "fatih",
        ] {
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
    fn rejects_clearly_different_words() {
        // Deliberately loose matching means a few near-misses get through
        // (a false wake just says "Yes bos!" and times out), but plainly
        // unrelated speech must not.
        for word in ["family", "fantastic", "computer", "hello", "yesterday"] {
            assert_eq!(remainder_of(word), None, "{word} should not wake");
        }
    }

    #[test]
    fn matches_when_asr_splits_the_name_in_two() {
        assert_eq!(remainder_of("fa tih"), Some(String::new()));
        assert_eq!(
            remainder_of("hello fa tih what is tazakka"),
            Some("what is tazakka".to_string())
        );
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
