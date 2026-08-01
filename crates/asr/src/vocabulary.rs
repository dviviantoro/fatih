//! Fuzzy-corrects ASR transcript words against a configurable list of known
//! vocabulary (`AppConfig.vocabulary_hints`).
//!
//! Whisper's spelling of a word it rarely hears is unstable across
//! utterances — "Tazakka" (a name central to this robot's knowledge base)
//! comes back as "tajaka", "tazaja", and other near-misses depending on the
//! recording. Rather than hardcoding that one word, admins can list any
//! word via `/config` and every ASR transcript gets each token nudged to
//! the nearest listed spelling, the same way `wake_phrase` already tolerates
//! misheard pronunciations of "fatih".

/// Tokens shorter than this are never corrected — edit distance on very
/// short words accepts almost anything, which would rewrite unrelated
/// common words into the hint.
const MIN_CORRECTION_LEN: usize = 4;

/// Standard iterative Levenshtein distance (two-row variant), same
/// algorithm as `orchestrator::wake_phrase::edit_distance`.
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

fn normalize(s: &str) -> String {
    s.chars().flat_map(char::to_lowercase).collect()
}

/// Parses `AppConfig.vocabulary_hints` (comma-separated) into
/// `(lowercased, canonical)` pairs, dropping anything blank or too short to
/// safely fuzzy-match.
fn parse_hints(hints: &str) -> Vec<(String, &str)> {
    hints
        .split(',')
        .map(str::trim)
        .filter(|h| h.chars().count() >= MIN_CORRECTION_LEN)
        .map(|h| (normalize(h), h))
        .collect()
}

/// Replaces `word`'s alphanumeric core with `canonical` if it's a close
/// enough fuzzy match to one of `hints`, preserving any leading/trailing
/// punctuation the tokenizer left attached ("tajaka," -> "Tazakka,").
fn correct_word(word: &str, hints: &[(String, &str)]) -> String {
    let chars: Vec<char> = word.chars().collect();
    let prefix_len = chars.iter().take_while(|c| !c.is_alphanumeric()).count();
    let suffix_len = chars
        .iter()
        .rev()
        .take_while(|c| !c.is_alphanumeric())
        .count();
    if prefix_len + suffix_len >= chars.len() {
        return word.to_string();
    }
    let core: String = normalize(
        &chars[prefix_len..chars.len() - suffix_len]
            .iter()
            .collect::<String>(),
    );
    if core.chars().count() < MIN_CORRECTION_LEN {
        return word.to_string();
    }

    for (hint_norm, canonical) in hints {
        // Scale the allowed distance with word length so short hints still
        // require a close match, capped at 2 so it never becomes a blanket
        // "replace with the hint" rule.
        let max_dist = (hint_norm.chars().count() / 3).clamp(1, 2);
        if edit_distance(&core, hint_norm) <= max_dist {
            let prefix: String = chars[..prefix_len].iter().collect();
            let suffix: String = chars[chars.len() - suffix_len..].iter().collect();
            return format!("{prefix}{canonical}{suffix}");
        }
    }
    word.to_string()
}

/// Applies fuzzy vocabulary correction to every word in `text`, per
/// `AppConfig.vocabulary_hints` (comma-separated canonical spellings).
/// Returns `text` unchanged if `hints` is empty/unset.
pub fn correct_vocabulary(text: &str, hints: &str) -> String {
    let hints = parse_hints(hints);
    if hints.is_empty() {
        return text.to_string();
    }
    text.split(' ')
        .map(|word| correct_word(word, &hints))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrects_common_mishearings_of_a_hinted_word() {
        for variant in ["tajaka", "tazaja", "tasaka", "tazakka"] {
            assert_eq!(
                correct_vocabulary(&format!("what is {variant}"), "Tazakka"),
                "what is Tazakka",
                "expected {variant} to correct to Tazakka"
            );
        }
    }

    #[test]
    fn preserves_surrounding_punctuation() {
        assert_eq!(
            correct_vocabulary("pondok modern tajaka, right?", "Tazakka"),
            "pondok modern Tazakka, right?"
        );
    }

    #[test]
    fn leaves_unrelated_words_alone() {
        assert_eq!(
            correct_vocabulary("what is the weather today", "Tazakka"),
            "what is the weather today"
        );
    }

    #[test]
    fn does_nothing_when_hints_empty() {
        assert_eq!(
            correct_vocabulary("what is tajaka", ""),
            "what is tajaka"
        );
    }

    #[test]
    fn supports_multiple_comma_separated_hints() {
        assert_eq!(
            correct_vocabulary("i study at tajaka near jombag", "Tazakka, Jombang"),
            "i study at Tazakka near Jombang"
        );
    }

    #[test]
    fn normalizes_casing_of_an_already_correct_word_too() {
        // Whisper decoding the word right but in the wrong case should still
        // snap to the admin's canonical spelling/capitalization.
        assert_eq!(
            correct_vocabulary("what is tazakka", "Tazakka"),
            "what is Tazakka"
        );
    }
}
