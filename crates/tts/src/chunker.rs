//! Streaming sentence-boundary chunker for the LLM token stream, per
//! architecture.md §5. Buffers incoming text pieces and emits complete
//! chunks as soon as a sentence or clause boundary is found.
//!
//! Splitting only on `.`/`!`/`?` made the first audio wait for an entire
//! sentence to finish generating, which on this board can be several
//! seconds of dead air before TTS even starts. Clause punctuation (`,`,
//! `;`, `:`, standalone `-`/em dash) is a natural place to also start
//! synthesizing: the chunk still reads as a complete phrase, but the next
//! clause can keep generating while it plays.

const MIN_CHUNK_WORDS: usize = 3;

const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "rd", "blvd", "dept", "inc", "ltd",
    "co", "corp", "etc", "vs", "i.e", "e.g", "ph.d",
];

fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

fn word_before(chars: &[char], dot_index: usize) -> Option<String> {
    if dot_index == 0 {
        return None;
    }
    let mut start = dot_index;
    while start > 0 && !chars[start - 1].is_whitespace() {
        start -= 1;
    }
    if start == dot_index {
        return None;
    }
    Some(
        chars[start..dot_index]
            .iter()
            .collect::<String>()
            .to_lowercase(),
    )
}

#[derive(Default)]
pub struct SentenceChunker {
    buffer: String,
}

impl SentenceChunker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds a new piece of streamed text; returns any chunks now ready to
    /// synthesize (zero or more, in order).
    pub fn push(&mut self, piece: &str) -> Vec<String> {
        self.buffer.push_str(piece);
        let mut chunks = Vec::new();
        while let Some(split_at) = self.find_split_point() {
            let chunk = self.buffer[..split_at].trim().to_string();
            self.buffer = self.buffer[split_at..].trim_start().to_string();
            if !chunk.is_empty() {
                chunks.push(chunk);
            }
        }
        chunks
    }

    /// Unconditionally returns and clears whatever text remains buffered,
    /// regardless of length. Call once the upstream LLM stream has ended.
    pub fn flush(&mut self) -> Option<String> {
        let remaining = std::mem::take(&mut self.buffer).trim().to_string();
        if remaining.is_empty() {
            None
        } else {
            Some(remaining)
        }
    }

    /// Earliest boundary (sentence-ender or clause punctuation, whichever
    /// comes first in the buffer) that leaves at least `MIN_CHUNK_WORDS` on
    /// its near side. Clause boundaries are considered unconditionally, not
    /// just as a fallback for long run-ons — the whole point is to start
    /// synthesizing the first clause as early as possible.
    fn find_split_point(&self) -> Option<usize> {
        let mut boundaries = self.sentence_ender_boundaries();
        boundaries.extend(self.clause_boundaries());
        boundaries.sort_unstable();
        for boundary in boundaries {
            let candidate = self.buffer[..boundary].trim();
            if word_count(candidate) >= MIN_CHUNK_WORDS {
                return Some(boundary);
            }
        }
        None
    }

    fn sentence_ender_boundaries(&self) -> Vec<usize> {
        let chars: Vec<char> = self.buffer.chars().collect();
        let mut boundaries = Vec::new();
        let mut byte_pos = 0;
        for (i, &c) in chars.iter().enumerate() {
            let char_len = c.len_utf8();
            if c == '.' || c == '!' || c == '?' || c == '\n' {
                let guarded = c == '.' && {
                    let preceded_by_digit = i > 0 && chars[i - 1].is_ascii_digit();
                    let followed_by_lowercase =
                        chars.get(i + 1).is_some_and(|nc| nc.is_lowercase());
                    let preceded_by_abbrev = word_before(&chars, i)
                        .is_some_and(|w| ABBREVIATIONS.contains(&w.as_str()));
                    preceded_by_digit || followed_by_lowercase || preceded_by_abbrev
                };
                if !guarded {
                    boundaries.push(byte_pos + char_len);
                }
            }
            byte_pos += char_len;
        }
        boundaries
    }

    /// Clause-level punctuation: comma, semicolon, colon, and a standalone
    /// dash (em/en dash, or a `-` with whitespace on both sides — not a
    /// hyphen inside a word like "well-known" or a negative number).
    fn clause_boundaries(&self) -> Vec<usize> {
        let chars: Vec<char> = self.buffer.chars().collect();
        let mut boundaries = Vec::new();
        let mut byte_pos = 0;
        for (i, &c) in chars.iter().enumerate() {
            let char_len = c.len_utf8();
            let is_clause_punct = match c {
                ',' | ';' | ':' | '\u{2014}' | '\u{2013}' => true,
                '-' => {
                    chars.get(i.wrapping_sub(1)).is_some_and(|p| p.is_whitespace())
                        && chars.get(i + 1).is_some_and(|n| n.is_whitespace())
                }
                _ => false,
            };
            if is_clause_punct {
                boundaries.push(byte_pos + char_len);
            }
            byte_pos += char_len;
        }
        boundaries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_simple_sentence_end() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("Hello there, how are you doing today. ");
        assert_eq!(chunks, vec!["Hello there, how are you doing today."]);
        assert_eq!(c.flush(), None);
    }

    #[test]
    fn does_not_split_on_decimal_number() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("The reading was 3.14 units today. ");
        assert_eq!(chunks, vec!["The reading was 3.14 units today."]);
    }

    #[test]
    fn does_not_split_on_abbreviation() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("Dr. Smith arrived early today. ");
        assert_eq!(chunks, vec!["Dr. Smith arrived early today."]);
    }

    #[test]
    fn does_not_split_when_followed_by_lowercase() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("This is e.g. an abbreviation used here. ");
        assert_eq!(chunks, vec!["This is e.g. an abbreviation used here."]);
    }

    #[test]
    fn splits_on_newline() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("First line here\nSecond line follows");
        assert_eq!(chunks, vec!["First line here"]);
    }

    #[test]
    fn merges_short_fragment_into_next_chunk() {
        let mut c = SentenceChunker::new();
        let first = c.push("Hi. ");
        assert!(first.is_empty(), "short fragment should not emit alone");
        let second = c.push("How are you doing today my friend?");
        assert_eq!(
            second,
            vec!["Hi. How are you doing today my friend?".to_string()]
        );
    }

    #[test]
    fn falls_back_to_comma_on_long_run_on_text() {
        let mut c = SentenceChunker::new();
        let words: Vec<String> = (0..35).map(|i| format!("word{i}")).collect();
        let mut text = words[..20].join(" ");
        text.push_str(", ");
        text.push_str(&words[20..].join(" "));
        let chunks = c.push(&text);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].ends_with(','));
    }

    #[test]
    fn splits_early_on_comma_not_just_at_sentence_end() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("First we will check the weather, then we will go outside.");
        assert_eq!(
            chunks,
            vec![
                "First we will check the weather,".to_string(),
                "then we will go outside.".to_string(),
            ]
        );
    }

    #[test]
    fn splits_on_semicolon_and_colon() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("Here is the plan: do this first; then do that next.");
        assert_eq!(
            chunks,
            vec![
                "Here is the plan:".to_string(),
                "do this first;".to_string(),
                "then do that next.".to_string(),
            ]
        );
    }

    #[test]
    fn splits_on_standalone_dash_but_not_hyphenated_word() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("It was a well-known fact - everyone agreed on it.");
        assert_eq!(
            chunks,
            vec![
                "It was a well-known fact -".to_string(),
                "everyone agreed on it.".to_string(),
            ]
        );
    }

    #[test]
    fn flush_returns_remaining_text_regardless_of_length() {
        let mut c = SentenceChunker::new();
        let mid = c.push("just two");
        assert!(mid.is_empty());
        assert_eq!(c.flush(), Some("just two".to_string()));
        assert_eq!(c.flush(), None);
    }

    #[test]
    fn incremental_token_by_token_push_matches_single_push() {
        let mut c = SentenceChunker::new();
        let mut chunks = Vec::new();
        for tok in [
            "Hello",
            " there",
            " friend",
            ".",
            " Second",
            " full",
            " sentence",
            ".",
        ] {
            chunks.extend(c.push(tok));
        }
        assert_eq!(chunks, vec!["Hello there friend.", "Second full sentence."]);
    }
}
