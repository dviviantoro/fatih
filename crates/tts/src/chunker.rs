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
//!
//! ## Why chunks grow after the first one
//!
//! Synthesis has a **large fixed cost per call** — measured at ~1.0s
//! regardless of text length (RESOURCE.md §7: 0.97s / 1.01s / 1.19s for
//! 6 / 37 / 116 characters). That cost is paid once per chunk, so splitting
//! every clause multiplies it: a four-clause reply pays ~4s of fixed cost to
//! say something a single call would have synthesized in ~1.1s. That is what
//! made synthesis "slower than realtime ... common enough" to break playback
//! drain detection (see `audio::PlaybackQueue::is_drained`).
//!
//! But a short first chunk is still right: it is bounded by how long we wait
//! for *LLM tokens*, not by the fixed cost, so emitting early is what gets
//! the robot talking sooner. After that, chunk N's playback covers chunk
//! N+1's synthesis, and bigger is strictly better — a ~12-word chunk plays
//! for several seconds against ~1.1s of synthesis, while a 3-word one plays
//! for about a second against ~1.0s and barely keeps up.
//!
//! Hence [`MIN_FIRST_CHUNK_WORDS`] to start fast, then a larger threshold to
//! amortize. This restores the intent of architecture.md §5's "fallback split
//! on comma" rule, which clause-level splitting had effectively turned into
//! the primary rule.
//!
//! ## Why sentences and clauses are gated differently
//!
//! Applying one amortizing threshold to *every* boundary overshot. A reply
//! whose later sentences were short (under 12 words — very common for a voice
//! assistant) matched no boundary at all, emitted nothing for the rest of the
//! stream, and was synthesized in a single call at [`SentenceChunker::flush`]
//! — that is, only after the LLM had entirely finished. Streaming bought
//! nothing in exactly the case it was meant to help.
//!
//! So the threshold now depends on what kind of boundary it is: a finished
//! sentence is already the natural unit for synthesis and only has to clear
//! [`MIN_STEADY_SENTENCE_WORDS`], while a mid-thought clause mark still has to
//! clear [`MIN_STEADY_CHUNK_WORDS`] before it is worth its own call.
//!
//! Note the ~1.0s figure above is the **CPU** cost. With TTS on the GPU a
//! chunk costs ~0.18s, so the amortization pressure is far weaker than these
//! thresholds assume — they are kept conservative because the CPU fallback is
//! still reachable when GPU memory is tight.

/// Minimum words in the **first** chunk of a reply. Small on purpose: this
/// one is racing LLM generation, not the fixed synthesis cost.
const MIN_FIRST_CHUNK_WORDS: usize = 3;

/// Minimum words before a **clause** mark (`,` `;` `:` dash) may split a
/// chunk after the first. Large enough that the chunk's own playback
/// comfortably outlasts the next chunk's synthesis — see the module docs for
/// the arithmetic. This is the "don't wait forever on a run-on sentence"
/// escape hatch, not the normal path.
const MIN_STEADY_CHUNK_WORDS: usize = 12;

/// Minimum words before a **sentence** ender (`.` `!` `?` newline) may split
/// a chunk after the first.
///
/// Deliberately far below [`MIN_STEADY_CHUNK_WORDS`]: a sentence is already
/// the natural prosodic unit for synthesis, so there is no quality reason to
/// withhold a finished one. Holding sentences to the clause threshold meant a
/// reply whose later sentences were short emitted *nothing* during streaming
/// and got synthesized in a single call at [`SentenceChunker::flush`] — i.e.
/// only after the LLM had completely finished, which is exactly the stall
/// streaming exists to avoid.
const MIN_STEADY_SENTENCE_WORDS: usize = 5;

/// Which kind of punctuation offered a split point. They carry different
/// thresholds, so the two cannot be collapsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundaryKind {
    /// `.` `!` `?` `\n` — a complete thought; cheap to speak on its own.
    Sentence,
    /// `,` `;` `:` `—` `–` ` - ` — mid-thought; only worth splitting on when
    /// the resulting chunk is long enough to pay for its own fixed cost.
    Clause,
}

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
    /// Whether a chunk has already been emitted for this reply, which is what
    /// switches the word threshold from "start fast" to "amortize" — see the
    /// module docs.
    emitted: bool,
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
                self.emitted = true;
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

    /// Words required on the near side of a split, by boundary kind.
    ///
    /// Before the first chunk everything uses the same small threshold — that
    /// one is racing LLM generation, not the fixed synthesis cost. Afterwards
    /// the two kinds diverge: sentences stay cheap to emit, clauses have to
    /// earn it. See the constants for why.
    fn min_words(&self, kind: BoundaryKind) -> usize {
        match (self.emitted, kind) {
            (false, _) => MIN_FIRST_CHUNK_WORDS,
            (true, BoundaryKind::Sentence) => MIN_STEADY_SENTENCE_WORDS,
            (true, BoundaryKind::Clause) => MIN_STEADY_CHUNK_WORDS,
        }
    }

    /// Earliest boundary that leaves at least [`Self::min_words`] for its own
    /// kind on the near side.
    ///
    /// Both kinds are always candidates; the per-kind word threshold is what
    /// throttles how often we actually split. That keeps clause marks
    /// available as the "don't wait forever on a run-on sentence" escape
    /// hatch architecture.md §5 intends, without letting them fire on every
    /// comma once the pipeline is primed — while still letting a finished
    /// sentence go out promptly.
    fn find_split_point(&self) -> Option<usize> {
        for (boundary, kind) in self.boundaries() {
            let candidate = self.buffer[..boundary].trim();
            if word_count(candidate) >= self.min_words(kind) {
                return Some(boundary);
            }
        }
        None
    }

    /// Byte offsets just past every sentence-ender or clause mark in the
    /// buffer, in ascending order.
    ///
    /// One pass rather than two: this used to build a separate `Vec<char>`
    /// copy of the whole buffer for each kind and then sort the merged
    /// result, on every streamed token.
    ///
    /// Sentence-enders are `.`/`!`/`?`/`\n`, with `.` guarded against
    /// decimals, known abbreviations, and a following lowercase letter.
    /// Clause marks are `,`/`;`/`:`, an em/en dash, or a `-` with whitespace
    /// on both sides (so "well-known" and negative numbers don't split).
    fn boundaries(&self) -> Vec<(usize, BoundaryKind)> {
        let chars: Vec<char> = self.buffer.chars().collect();
        let mut boundaries = Vec::new();
        let mut byte_pos = 0;
        for (i, &c) in chars.iter().enumerate() {
            let char_len = c.len_utf8();
            let kind = match c {
                '.' => {
                    let preceded_by_digit = i > 0 && chars[i - 1].is_ascii_digit();
                    let followed_by_lowercase =
                        chars.get(i + 1).is_some_and(|nc| nc.is_lowercase());
                    let preceded_by_abbrev = word_before(&chars, i)
                        .is_some_and(|w| ABBREVIATIONS.contains(&w.as_str()));
                    (!(preceded_by_digit || followed_by_lowercase || preceded_by_abbrev))
                        .then_some(BoundaryKind::Sentence)
                }
                '!' | '?' | '\n' => Some(BoundaryKind::Sentence),
                ',' | ';' | ':' | '\u{2014}' | '\u{2013}' => Some(BoundaryKind::Clause),
                '-' => (chars.get(i.wrapping_sub(1)).is_some_and(|p| p.is_whitespace())
                    && chars.get(i + 1).is_some_and(|n| n.is_whitespace()))
                .then_some(BoundaryKind::Clause),
                _ => None,
            };
            if let Some(kind) = kind {
                boundaries.push((byte_pos + char_len, kind));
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

    /// The *first* chunk still splits at the earliest clause mark, so the
    /// robot starts speaking as soon as possible — but the remainder is then
    /// held back rather than becoming its own tiny synthesis call. See the
    /// module docs on the fixed per-call cost.
    #[test]
    fn splits_early_on_comma_for_the_first_chunk_then_holds() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("First we will check the weather, then we will go outside.");
        // Two chunks: the comma releases the first (MIN_FIRST_CHUNK_WORDS),
        // and the 5-word tail is a *complete sentence*, so it clears
        // MIN_STEADY_SENTENCE_WORDS and goes out too rather than waiting for
        // the stream to end. Nothing is left to flush.
        assert_eq!(
            chunks,
            vec![
                "First we will check the weather,".to_string(),
                "then we will go outside.".to_string(),
            ]
        );
        assert_eq!(c.flush(), None);
    }

    #[test]
    fn semicolons_and_colons_are_boundaries_but_only_the_first_fires_early() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("Here is the plan: do this first; then do that next.");
        // The colon releases chunk one. The remainder's internal semicolon is
        // a *clause* mark and stays gated at 12 words, so it does not split
        // there; the closing period does, as a 7-word sentence.
        assert_eq!(
            chunks,
            vec![
                "Here is the plan:".to_string(),
                "do this first; then do that next.".to_string(),
            ]
        );
        assert_eq!(c.flush(), None);
    }

    #[test]
    fn splits_on_standalone_dash_but_not_hyphenated_word() {
        let mut c = SentenceChunker::new();
        let chunks = c.push("It was a well-known fact - everyone agreed on it.");
        // Split at the standalone dash, not inside "well-known".
        assert_eq!(chunks, vec!["It was a well-known fact -".to_string()]);
        assert_eq!(c.flush(), Some("everyone agreed on it.".to_string()));
    }

    /// The core of the fixed-cost fix: once the first chunk is out, short
    /// clauses must accumulate instead of each becoming its own TTS call.
    #[test]
    fn later_chunks_accumulate_past_short_clauses() {
        let mut c = SentenceChunker::new();
        // First chunk leaves immediately (clears MIN_FIRST_CHUNK_WORDS).
        let first = c.push("Sure thing my friend, ");
        assert_eq!(first, vec!["Sure thing my friend,".to_string()]);

        // Four short clauses that would each have been a separate chunk (and
        // a separate ~1.0s synthesis call) under the old unconditional
        // clause splitting.
        let next = c.push("one, two, three, four, ");
        assert!(
            next.is_empty(),
            "short clauses must accumulate after the first chunk, got {next:?}"
        );

        // Only once enough words have piled up does a boundary fire.
        let later = c.push("and here are several more words to cross the threshold, done.");
        assert_eq!(later.len(), 1, "expected exactly one amortized chunk, got {later:?}");
        assert!(later[0].split_whitespace().count() >= MIN_STEADY_CHUNK_WORDS);
    }

    /// The regression this pairs with `later_chunks_accumulate_past_short_clauses`:
    /// a *sentence* that ends short must still go out during streaming.
    ///
    /// Holding sentences to the 12-word clause threshold meant a reply whose
    /// later sentences were brief emitted nothing at all until `flush()` — so
    /// the robot stayed silent until the LLM had completely finished, which is
    /// precisely the stall streaming exists to prevent.
    #[test]
    fn short_later_sentences_still_emit_during_streaming() {
        let mut c = SentenceChunker::new();
        assert_eq!(
            c.push("Sure thing my friend, "),
            vec!["Sure thing my friend,".to_string()]
        );

        // Seven words: well under MIN_STEADY_CHUNK_WORDS, comfortably over
        // MIN_STEADY_SENTENCE_WORDS.
        let next = c.push("The meeting is at three today. ");
        assert_eq!(
            next,
            vec!["The meeting is at three today.".to_string()],
            "a finished sentence must not wait for the clause threshold"
        );
    }

    /// The sentence threshold is a floor, not an invitation: a two-word
    /// sentence still merges forward rather than paying its own fixed cost.
    #[test]
    fn very_short_later_sentences_still_merge_forward() {
        let mut c = SentenceChunker::new();
        assert_eq!(c.push("Okay lets go. "), vec!["Okay lets go.".to_string()]);

        let next = c.push("Sure. ");
        assert!(
            next.is_empty(),
            "a 1-word sentence is below MIN_STEADY_SENTENCE_WORDS, got {next:?}"
        );
        assert_eq!(
            c.push("That works for me too."),
            vec!["Sure. That works for me too.".to_string()]
        );
    }

    /// A long run-on with no sentence-ender must still split on a clause mark
    /// rather than buffering the whole reply — architecture.md §5's escape hatch.
    #[test]
    fn long_run_on_still_splits_on_a_clause_mark_after_the_first_chunk() {
        let mut c = SentenceChunker::new();
        assert_eq!(
            c.push("Starting off right now, "),
            vec!["Starting off right now,".to_string()]
        );

        let words: Vec<String> = (0..40).map(|i| format!("word{i}")).collect();
        let chunks = c.push(&format!("{}, tail", words.join(" ")));
        assert_eq!(chunks.len(), 1, "run-on should split at the comma");
        assert!(chunks[0].ends_with(','));
    }

    #[test]
    fn flush_returns_remaining_text_regardless_of_length() {
        let mut c = SentenceChunker::new();
        let mid = c.push("just two");
        assert!(mid.is_empty());
        assert_eq!(c.flush(), Some("just two".to_string()));
        assert_eq!(c.flush(), None);
    }

    /// Mirrors how `orchestrator::speak_response` drives this: push every
    /// streamed piece, then `flush()` once the LLM stream ends.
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
        chunks.extend(c.flush());
        assert_eq!(chunks, vec!["Hello there friend.", "Second full sentence."]);
    }
}
