use std::path::Path;

use crate::RagError;

/// Extracts plain text from an uploaded document's raw bytes, dispatching on
/// file extension/MIME type. PDF/TXT/MD per `PRD.md` §9's stated minimum
/// support — scanned/image-heavy PDFs are explicitly out of scope (no OCR).
pub fn extract_text(filename: &str, mime_type: &str, bytes: &[u8]) -> Result<String, RagError> {
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_lowercase();

    let raw = if ext == "pdf" || mime_type == "application/pdf" {
        pdf_extract::extract_text_from_mem(bytes).map_err(|e| RagError::Extraction(e.to_string()))?
    } else if ext == "txt" || ext == "md" || mime_type.starts_with("text/") {
        String::from_utf8(bytes.to_vec()).map_err(|e| RagError::Extraction(e.to_string()))?
    } else {
        return Err(RagError::UnsupportedFileType(mime_type.to_string()));
    };
    Ok(sanitize_extracted(&raw))
}

/// Strips control characters that survive extraction but cannot be sent to
/// the LLM.
///
/// **This is not cosmetic.** `pdf_extract` regularly emits NUL bytes for
/// glyphs it cannot map — a real 23-chunk PDF ingested here contained 496 of
/// them across 20 chunks. llama.cpp's chat template goes through a
/// `CString`, which rejects interior NULs outright, so every affected call
/// died with `chat template error: nul byte found in provided data`. The
/// damage was silent and total: per-chunk metadata extraction caught the
/// error and stored empty metadata (22 of 23 chunks had no summary or
/// topics), and any later chat that *retrieved* one of those chunks failed
/// with a 500 instead of answering.
///
/// Newline, carriage return and tab are kept — they carry real structure.
/// Everything else below 0x20, plus DEL, goes.
fn sanitize_extracted(text: &str) -> String {
    text.chars()
        .filter(|&c| !c.is_control() || c == '\n' || c == '\r' || c == '\t')
        .collect()
}

/// Splits `text` into sentences on `.`/`!`/`?` followed by whitespace.
///
/// Deliberately simple, and deliberately *not* abbreviation-aware: the input
/// is PDF-extracted prose in several languages, where a cleverer splitter has
/// more ways to be wrong than right. Over-splitting is harmless here — the
/// semantic chunker merges short runs back together — while under-splitting
/// would hide a topic boundary from it entirely.
///
/// Trailing quotes and brackets are tolerated after the terminator so
/// `he said "yes." Then` breaks in the right place.
pub fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    for (idx, ch) in text.char_indices() {
        if !matches!(ch, '.' | '!' | '?') {
            continue;
        }
        // Skip any closing punctuation directly after the terminator.
        let mut end = idx + ch.len_utf8();
        while end < bytes.len() && matches!(bytes[end], b'"' | b'\'' | b')' | b']') {
            end += 1;
        }
        let followed_by_space = text[end..]
            .chars()
            .next()
            .is_none_or(char::is_whitespace);
        if !followed_by_space {
            continue;
        }
        let piece = text[start..end].trim();
        if !piece.is_empty() {
            out.push(piece);
        }
        start = end;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Minimum number of detected "Q:" markers before text is treated as
/// Q&A-formatted rather than prose containing a stray "Q:" — see
/// [`qa_entry_starts`].
const MIN_QA_ENTRIES: usize = 3;

/// Markers that explicitly open a question. Extended beyond the original
/// `"Q:"` because the same document class in Indonesian uses none of it.
const QUESTION_MARKERS: &[&str] = &["Q:", "Pertanyaan:", "Tanya:"];

/// Markers that open an answer. These never start a chunk — a chunk must
/// begin at the *question* — but their presence is what proves an enumerated
/// document is really Q&A and not prose containing a numbered list.
const ANSWER_MARKERS: &[&str] = &["Jawaban:", "Answer:", "A:"];

/// Words an Indonesian enumerator can be built from ("satu.", "dua belas.",
/// "dua puluh satu."). A closed set, so a sentence starting with an ordinary
/// word is never mistaken for a list item.
const ID_NUMERAL_WORDS: &[&str] = &[
    "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh",
    "sebelas", "belas", "puluh", "seratus", "ratus", "seribu", "ribu",
];

/// Fraction of candidate spans that must contain an answer marker before an
/// enumerated split is trusted.
///
/// This is the guard that keeps a normal prose document with a numbered list
/// from being shredded into fragments. Not 100%: a real Q&A transcript has
/// the odd entry whose answer marker was mangled by PDF extraction.
const ENUMERATED_QA_CONFIRMATION: f32 = 0.6;

fn find_all(text: &str, marker: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = text[from..].find(marker) {
        out.push(from + rel);
        from += rel + marker.len();
    }
    out
}

/// Whether `word` (already lowercased, punctuation-free) can be part of an
/// Indonesian enumerator.
fn is_numeral_word(word: &str) -> bool {
    ID_NUMERAL_WORDS.contains(&word)
}

/// Parses an Indonesian numeral phrase ("dua puluh satu") or a digit run
/// ("21") to its value. `None` if the words are not a numeral.
///
/// The inverse of `tts::normalize::spell_id`. Kept local rather than shared
/// because `rag` has no reason to depend on `tts`, and this only needs the
/// enumeration range.
fn parse_numeral(words: &[&str]) -> Option<u32> {
    if words.is_empty() || words.len() > 3 {
        return None;
    }
    let w: Vec<String> = words
        .iter()
        .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .collect();
    if w.iter().any(|s| s.is_empty()) {
        return None;
    }
    if w.len() == 1 {
        if let Ok(n) = w[0].parse::<u32>() {
            return Some(n);
        }
    }
    let ones = |s: &str| -> Option<u32> {
        Some(match s {
            "satu" => 1, "dua" => 2, "tiga" => 3, "empat" => 4, "lima" => 5,
            "enam" => 6, "tujuh" => 7, "delapan" => 8, "sembilan" => 9,
            _ => return None,
        })
    };
    match w.len() {
        1 => match w[0].as_str() {
            "sepuluh" => Some(10),
            "sebelas" => Some(11),
            other => ones(other),
        },
        2 => match w[1].as_str() {
            // "dua belas" = 12, "sembilan belas" = 19
            "belas" => ones(&w[0]).map(|n| 10 + n),
            // "dua puluh" = 20
            "puluh" => ones(&w[0]).map(|n| 10 * n),
            _ => None,
        },
        // "dua puluh satu" = 21
        3 if w[1] == "puluh" => Some(10 * ones(&w[0])? + ones(&w[2])?),
        _ => None,
    }
}

/// Byte offsets where a new enumerated entry starts.
///
/// Entries are found by their *numbering being a rising sequence*, not by
/// sitting at a sentence boundary. That distinction is the whole fix: PDF
/// extraction drops the terminator before a list number often enough to
/// matter — measured on a real corpus, entry three appeared as
/// `"… dan Muhammad Bisri tiga. Al-Fatih, …"` with no period at all — so a
/// sentence-position test finds some entries and silently misses others,
/// which is worse than finding none.
///
/// A rising run is also a far better guard against false positives than
/// sentence position ever was. Figures quoted inside prose ("lima puluh empat
/// pesantren di dua puluh tiga provinsi") do not count *upward from one*, so
/// the longest increasing subsequence discards them while keeping 1, 2, 3, …
fn enumerated_entry_starts(text: &str) -> Vec<usize> {
    // Candidate: 1-3 words immediately before a "." followed by whitespace.
    //
    // Any whitespace, not the literal ". " — PDF extraction commonly puts a
    // newline after a list number, and matching only period-space found
    // nothing on the very document this exists for. (It was invisible at
    // first because the word-chunker's `join(" ")` had already collapsed
    // whitespace in everything downstream.)
    let mut candidates: Vec<(usize, u32)> = Vec::new();
    for (dot, _) in text.match_indices('.') {
        let follows_whitespace = text[dot + 1..]
            .chars()
            .next()
            .is_none_or(char::is_whitespace);
        if !follows_whitespace {
            continue;
        }
        let before = &text[..dot];
        let mut taken: Vec<(usize, &str)> = Vec::new();
        let mut cursor = before.len();
        for _ in 0..3 {
            let trimmed = before[..cursor].trim_end();
            if trimmed.is_empty() {
                break;
            }
            let start = trimmed.rfind(char::is_whitespace).map(|p| p + 1).unwrap_or(0);
            taken.insert(0, (start, &trimmed[start..]));
            cursor = start;
            let words: Vec<&str> = taken.iter().map(|(_, w)| *w).collect();
            if let Some(value) = parse_numeral(&words) {
                candidates.push((taken[0].0, value));
            }
        }
    }
    // Longest strictly increasing run by value, preferring the longest chain.
    // O(n^2) over a handful of candidates, and far clearer than the O(n log n)
    // form for a list this size.
    candidates.sort_by_key(|(pos, _)| *pos);
    candidates.dedup_by_key(|(pos, _)| *pos);
    if candidates.is_empty() {
        return Vec::new();
    }
    let n = candidates.len();
    let mut best_len = vec![1usize; n];
    let mut prev = vec![usize::MAX; n];
    for i in 1..n {
        for j in 0..i {
            if candidates[j].1 < candidates[i].1 && best_len[j] + 1 > best_len[i] {
                best_len[i] = best_len[j] + 1;
                prev[i] = j;
            }
        }
    }
    let mut tail = (0..n).max_by_key(|&i| best_len[i]).unwrap_or(0);
    let mut chain = Vec::new();
    while tail != usize::MAX {
        chain.push(candidates[tail].0);
        tail = prev[tail];
    }
    chain.reverse();
    chain
}

/// Byte offsets where a new FAQ/Q&A entry starts, if the text really looks
/// like a repeating Q&A structure rather than prose that happens to contain
/// one such cue.
///
/// PDF extraction reliably keeps `Q:`/`A:` markers even when it drops
/// other structural cues like horizontal-rule separators (`---`) between
/// entries — verified against a real ingested document (`crates/rag`'s
/// session history investigating a RAG-retrieval failure) whose source PDF
/// literally documented "each entry separated by `---`" for exactly this
/// purpose, but whose *extracted* text had no `---` left in it at all.
///
/// Two detectors, tried in order:
///
/// 1. **Explicit question markers.** Cheap and unambiguous.
/// 2. **Enumerated entries confirmed by answer markers.** Needed because the
///    same document class in Indonesian carries no `"Q:"` at all — it numbers
///    entries (`"sembilan."`) and marks answers `"Jawaban:"`. Measured on a
///    real corpus, detector 1 found nothing and 31 self-contained entries were
///    word-chunked into 8, splitting questions in half at the boundaries; the
///    embedding of each chunk was then a mean over four unrelated topics.
///
/// Detector 2 requires answer markers inside most spans precisely so that a
/// prose document with a numbered list is left to the word-window path.
fn qa_entry_starts(text: &str) -> Vec<usize> {
    let mut marker_starts: Vec<usize> = QUESTION_MARKERS
        .iter()
        .flat_map(|m| find_all(text, m))
        .collect();
    marker_starts.sort_unstable();
    marker_starts.dedup();
    if marker_starts.len() >= MIN_QA_ENTRIES {
        return marker_starts;
    }

    let enumerated = enumerated_entry_starts(text);
    if enumerated.len() < MIN_QA_ENTRIES {
        return Vec::new();
    }

    // Confirm it is Q&A, not a numbered list in prose.
    let answer_positions: Vec<usize> = ANSWER_MARKERS
        .iter()
        .flat_map(|m| find_all(text, m))
        .collect();
    if answer_positions.is_empty() {
        return Vec::new();
    }
    let confirmed = enumerated
        .windows(2)
        .filter(|w| answer_positions.iter().any(|p| *p > w[0] && *p < w[1]))
        .count();
    // `windows(2)` yields one fewer span than there are starts; the trailing
    // span (last start to end of text) is checked separately.
    let trailing = enumerated
        .last()
        .is_some_and(|&last| answer_positions.iter().any(|p| *p > last));
    let spans = enumerated.len().max(1);
    let confirmed = confirmed + usize::from(trailing);
    if (confirmed as f32) < ENUMERATED_QA_CONFIRMATION * spans as f32 {
        return Vec::new();
    }
    enumerated
}

/// One chunk per Q&A entry (see [`qa_entry_starts`]) — not grouped up to a
/// word budget. Grouping several entries per chunk was tried first and
/// still diluted embeddings badly enough to break retrieval (verified
/// against the real document that motivated this: even capped at 500
/// words, 8-9 short entries packed into one chunk), because a Q&A entry is
/// a complete, independent topic on its own, unlike a window of continuous
/// prose where neighboring words share context. This also matches what the
/// source document that motivated this fix explicitly says its own
/// structure means: "each entry is a self-contained block ... separated to
/// make it easy to split *per chunk*" — one entry, one chunk, exactly.
fn chunk_by_qa_entries(text: &str, starts: &[usize]) -> Vec<String> {
    // Callers only reach here when `qa_entry_starts` found at least
    // MIN_QA_ENTRIES, but this runs on arbitrary uploaded documents — return
    // empty rather than panic if that ever stops holding.
    let Some(&last) = starts.last() else {
        return Vec::new();
    };
    let mut bounds: Vec<(usize, usize)> = starts.windows(2).map(|w| (w[0], w[1])).collect();
    bounds.push((last, text.len()));
    // Deliberately does NOT prepend any preamble before the first "Q:"
    // (title/source/format boilerplate, as in the document that motivated
    // this) to entry one. That was tried first and made entry one's
    // embedding noticeably worse — a real query against the re-ingested
    // document ranked it below unrelated entries because ~40% of its text
    // was generic document-format description rather than answer content.
    // Boilerplate isn't answer content either way, so dropping it outright
    // beats diluting the one entry it would have attached to.

    bounds
        .into_iter()
        .map(|(start, end)| text[start..end].trim().to_string())
        .filter(|entry| !entry.is_empty())
        .collect()
}

/// Chunks `text` for embedding/retrieval. Q&A/FAQ-formatted text (see
/// [`qa_entry_starts`]) is split one chunk per entry so each chunk stays
/// topically coherent; anything else falls back to fixed-window word-based
/// chunking with overlap, per `architecture.md` §6.1 ("start with
/// fixed-window for simplicity: ~500 tokens, ~50 token overlap"). Uses
/// whitespace-split words as a token approximation — good enough for
/// chunk-boundary purposes without coupling chunking to a specific
/// tokenizer.
/// One chunk per detected Q&A/FAQ entry, or empty if the text carries no
/// such structure.
///
/// Split out so ingestion can try the exact, marker-based path first and fall
/// through to semantic chunking when it does not apply, without the caller
/// having to know which one ran.
pub fn chunk_text_markers_only(text: &str) -> Vec<String> {
    let starts = qa_entry_starts(text);
    if starts.is_empty() {
        return Vec::new();
    }
    chunk_by_qa_entries(text, &starts)
}

pub fn chunk_text(text: &str, chunk_words: usize, overlap_words: usize) -> Vec<String> {
    let chunk_words = chunk_words.max(1);

    let marker_chunks = chunk_text_markers_only(text);
    if !marker_chunks.is_empty() {
        return marker_chunks;
    }

    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    loop {
        let hard_end = (start + chunk_words).min(words.len());
        let end = snap_to_sentence_end(&words, start, hard_end, chunk_words);
        chunks.push(words[start..end].join(" "));
        if end >= words.len() {
            break;
        }
        // Step from the boundary actually used, not from a fixed stride, so
        // overlap stays meaningful after a boundary moves.
        start = end.saturating_sub(overlap_words).max(start + 1);
    }
    chunks
}

/// Pulls a chunk boundary back to the end of the last complete sentence,
/// provided one is close enough.
///
/// A fixed word window cuts sentences — and, in a Q&A transcript, questions —
/// in half. Observed on a real corpus: one chunk ended `"…pasti nggak
/// jauh-jauh dari Panca Jiwa."` and the next began `"yang dipercaya memimpin
/// Pondok Modern Tazakka? Jawaban: …"`, so neither chunk held a complete
/// question and the retrieved evidence read as a fragment to the model.
///
/// Bounded by `SENTENCE_SNAP_FRACTION` and never moved past `start`: a
/// document with very long sentences keeps the hard boundary rather than
/// collapsing to tiny chunks, and progress is always guaranteed.
fn snap_to_sentence_end(words: &[&str], start: usize, hard_end: usize, chunk_words: usize) -> usize {
    /// How far back a boundary may move, as a fraction of the window.
    const SENTENCE_SNAP_FRACTION: f32 = 0.35;

    if hard_end >= words.len() {
        return hard_end;
    }
    let budget = ((chunk_words as f32) * SENTENCE_SNAP_FRACTION) as usize;
    let floor = hard_end.saturating_sub(budget).max(start + 1);
    for idx in (floor..hard_end).rev() {
        let ends_sentence = words[idx]
            .trim_end_matches(|c: char| c == '"' || c == '\'' || c == ')' || c == ']')
            .ends_with(['.', '!', '?']);
        if ends_sentence {
            return idx + 1;
        }
    }
    hard_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_sentences_breaks_on_terminators() {
        let s = split_sentences("Satu dua. Tiga empat! Lima enam? Tujuh");
        assert_eq!(s, ["Satu dua.", "Tiga empat!", "Lima enam?", "Tujuh"]);
    }

    /// A decimal or an acronym must not end a sentence — the terminator only
    /// counts when whitespace follows.
    #[test]
    fn split_sentences_ignores_terminators_inside_tokens() {
        let s = split_sentences("Ada 1.63 orang di sini. Selesai.");
        assert_eq!(s, ["Ada 1.63 orang di sini.", "Selesai."]);
    }

    #[test]
    fn split_sentences_allows_closing_punctuation() {
        let s = split_sentences(r#"Dia bilang "ya." Lalu pergi."#);
        assert_eq!(s.len(), 2, "got {s:?}");
        assert!(s[0].ends_with('"'));
    }

    #[test]
    fn split_sentences_handles_empty_and_single() {
        assert!(split_sentences("   ").is_empty());
        assert_eq!(split_sentences("Hanya satu kalimat"), ["Hanya satu kalimat"]);
    }

    #[test]
    fn chunk_text_empty_input_yields_no_chunks() {
        assert!(chunk_text("", 500, 50).is_empty());
        assert!(chunk_text("   ", 500, 50).is_empty());
    }

    #[test]
    fn chunk_text_shorter_than_window_yields_one_chunk() {
        let chunks = chunk_text("the quick brown fox", 500, 50);
        assert_eq!(chunks, vec!["the quick brown fox".to_string()]);
    }

    #[test]
    fn chunk_text_splits_with_overlap() {
        let words: Vec<String> = (0..1000).map(|i| i.to_string()).collect();
        let text = words.join(" ");
        let chunks = chunk_text(&text, 500, 50);
        // step = 450, so chunk boundaries: [0,500), [450,950), [900,1000)
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].split_whitespace().count(), 500);
        assert_eq!(chunks[1].split_whitespace().count(), 500);
        // last chunk covers the remainder
        assert!(chunks[2].starts_with("900 "));
        assert!(chunks[2].ends_with("999"));
        // overlap: chunk 0's last 50 words match the start of chunk 1
        let chunk0_words: Vec<&str> = chunks[0].split_whitespace().collect();
        let chunk1_words: Vec<&str> = chunks[1].split_whitespace().collect();
        assert_eq!(&chunk0_words[450..500], &chunk1_words[0..50]);
    }

    #[test]
    fn chunk_text_splits_one_chunk_per_qa_entry() {
        let text = "Sejarah Q: Kapan berdiri? A: Tahun seribu sembilan ratus. Kata kunci: sejarah \
                     Kepemimpinan Q: Siapa pimpinan? A: Kiyai Haji. Kata kunci: pimpinan \
                     Nilai Q: Apa motonya? A: Berbudi tinggi. Kata kunci: moto";
        let chunks = chunk_text(text, 500, 50);
        // Each entry gets its own chunk regardless of the word cap — three
        // short entries well under 500 words would all fit in one window,
        // but bundling distinct topics together is exactly what dilutes
        // retrieval (see this function's doc comment), so QA-detected text
        // ignores chunk_words entirely and splits per entry.
        assert_eq!(chunks.len(), 3);
        assert!(chunks[0].contains("Kapan berdiri?"));
        assert!(!chunks[0].contains("Siapa pimpinan?"));
        assert!(chunks[1].contains("Siapa pimpinan?"));
        assert!(chunks[2].contains("Apa motonya?"));
    }

    #[test]
    fn chunk_text_keeps_a_large_qa_entry_whole_regardless_of_chunk_words() {
        let long_answer = "kata ".repeat(200);
        let text = format!(
            "Sejarah Q: Kapan berdiri? A: {long_answer}Kata kunci: sejarah \
             Kepemimpinan Q: Siapa pimpinan? A: singkat. Kata kunci: pimpinan \
             Nilai Q: Apa motonya? A: singkat juga. Kata kunci: moto"
        );
        // A small chunk_words (100) would split prose into several windows,
        // but QA-formatted text ignores it — one chunk per entry, however
        // large that entry is.
        let chunks = chunk_text(&text, 100, 10);
        assert_eq!(chunks.len(), 3);
        assert!(chunks[0].split_whitespace().count() > 100);
        assert!(chunks[1].contains("Siapa pimpinan?"));
        assert!(chunks[2].contains("Apa motonya?"));
    }

    /// The document class that motivated this: Indonesian, no `"Q:"` anywhere,
    /// entries numbered with spelled-out ordinals and answers marked
    /// `"Jawaban:"`. Before this was detected, 31 such entries were
    /// word-chunked into 8, cutting questions in half at the boundaries.
    #[test]
    fn chunk_text_splits_indonesian_enumerated_qa_one_per_entry() {
        let text = "Basis Data Tanya-Jawab. \
                    satu. Sebenarnya Tazakka itu apa? Jawaban: Sebuah pondok modern. \
                    dua. Siapa yang memimpin? Jawaban: Anang Rikza Masyhadi. \
                    tiga. Berapa jumlah santri? Jawaban: Ada 925 santri. \
                    dua belas. Apa itu AIST? Jawaban: Sebuah sistem digital.";
        let chunks = chunk_text(text, 160, 32);
        assert_eq!(chunks.len(), 4, "expected one chunk per entry, got {chunks:#?}");
        for c in &chunks {
            assert_eq!(c.matches("Jawaban:").count(), 1, "each chunk holds exactly one answer: {c}");
        }
        assert!(chunks[0].starts_with("satu."));
        assert!(chunks[1].contains("Siapa yang memimpin?"));
        assert!(chunks[3].starts_with("dua belas."));
        // Preamble before the first entry is dropped, as for "Q:" documents.
        assert!(!chunks[0].contains("Basis Data"));
    }

    /// The case that defeated a sentence-boundary-based detector on the real
    /// corpus: PDF extraction dropped the terminator before entry three, so
    /// it reads `"… dan Muhammad Bisri tiga. Al-Fatih, …"`. Detection must
    /// key on the numbering rising, not on where sentences end.
    #[test]
    fn chunk_text_splits_enumerated_qa_even_without_a_preceding_period() {
        let text = "satu. Tazakka itu apa? Jawaban: Sebuah pondok modern. \
                    dua. Siapa pemimpinnya? Jawaban: Anang Rikza Masyhadi dan Muhammad Bisri \
                    tiga. Berapa santrinya? Jawaban: Ada 925 santri \
                    empat. Di mana lokasinya? Jawaban: Di Batang, Jawa Tengah.";
        let chunks = chunk_text(text, 160, 32);
        assert_eq!(chunks.len(), 4, "missing periods must not hide entries: {chunks:#?}");
        assert!(chunks[2].starts_with("tiga."), "entry three: {:?}", chunks[2]);
        for c in &chunks {
            assert_eq!(c.matches("Jawaban:").count(), 1, "one answer per chunk: {c}");
        }
    }

    /// PDF extraction commonly emits a newline after a list number. Matching
    /// only the literal ". " found nothing on the real document this feature
    /// exists for.
    #[test]
    fn chunk_text_splits_enumerated_qa_across_newlines() {
        let text = "satu.\nTazakka itu apa?\nJawaban: Sebuah pondok modern.\n\
                    dua.\nSiapa pemimpinnya?\nJawaban: Anang Rikza Masyhadi.\n\
                    tiga.\nBerapa santrinya?\nJawaban: Ada 925 santri.\n\
                    empat.\nDi mana lokasinya?\nJawaban: Di Batang.";
        let chunks = chunk_text(text, 160, 32);
        assert_eq!(chunks.len(), 4, "newline-separated entries must split: {chunks:#?}");
        for c in &chunks {
            assert_eq!(c.matches("Jawaban:").count(), 1, "one answer per chunk: {c}");
        }
    }

    /// Figures quoted inside prose do not count upward from one, so the
    /// rising-run requirement discards them.
    #[test]
    fn chunk_text_ignores_descending_or_unrelated_figures() {
        let text = "AIST dipakai lima puluh empat pesantren. Naik dari empat puluh empat \
                    pesantren. Sebelumnya dua puluh tiga pesantren. Jawaban: begitu.";
        let chunks = chunk_text(text, 1000, 0);
        assert_eq!(chunks.len(), 1, "prose figures are not an enumeration: {chunks:#?}");
    }

    /// The guard that keeps this from shredding ordinary prose: a numbered
    /// list with no answer markers must fall through to word chunking.
    #[test]
    fn chunk_text_does_not_split_a_numbered_list_in_prose() {
        let text = "Panduan instalasi. \
                    satu. Pasang kabel daya ke stopkontak. \
                    dua. Nyalakan sakelar di bagian belakang. \
                    tiga. Tunggu lampu indikator menyala hijau. \
                    empat. Buka aplikasi di ponsel Anda.";
        let chunks = chunk_text(text, 1000, 0);
        assert_eq!(chunks.len(), 1, "prose must not be split per list item: {chunks:#?}");
    }

    /// A figure written mid-sentence must not open a spurious entry.
    #[test]
    fn chunk_text_ignores_numerals_mid_sentence() {
        let text = "AIST sudah dipakai oleh lima puluh empat pesantren di dua puluh tiga \
                    provinsi, naik dari empat puluh empat pesantren tahun lalu. Jawaban: ya.";
        let chunks = chunk_text(text, 1000, 0);
        assert_eq!(chunks.len(), 1, "mid-sentence numerals are not enumerators: {chunks:#?}");
    }

    /// Prose chunks must end on a sentence, not mid-clause.
    #[test]
    fn chunk_text_prefers_sentence_boundaries() {
        // Six 5-word sentences; a 12-word window would cut sentence 3 in half.
        let text = "aaa bbb ccc ddd satu. eee fff ggg hhh dua. iii jjj kkk lll tiga. \
                    mmm nnn ooo ppp empat. qqq rrr sss ttt lima.";
        let chunks = chunk_text(text, 12, 0);
        for c in &chunks {
            let last = c.split_whitespace().next_back().unwrap();
            assert!(
                last.ends_with('.'),
                "chunk should end on a sentence, ended with {last:?} in {c:?}"
            );
        }
        // No text is lost by moving the boundary.
        let rejoined: String = chunks.join(" ");
        for token in ["aaa", "lima.", "tiga."] {
            assert!(rejoined.contains(token), "lost {token}");
        }
    }

    /// A document whose "sentence" is longer than the snap budget must keep
    /// the hard boundary rather than collapsing to tiny chunks or looping.
    #[test]
    fn chunk_text_falls_back_to_the_hard_boundary_without_sentence_ends() {
        let text = (1..=60).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
        let chunks = chunk_text(&text, 10, 0);
        assert!(chunks.len() >= 6, "expected ~6 chunks, got {}", chunks.len());
        assert!(chunks.iter().all(|c| !c.is_empty()));
    }

    #[test]
    fn chunk_text_ignores_a_stray_qa_marker_in_prose() {
        // Only one "Q:" — below MIN_QA_ENTRIES — so this must fall back to
        // plain fixed-window chunking, not be treated as Q&A-formatted.
        let words: Vec<String> = (0..600).map(|i| i.to_string()).collect();
        let text = format!("Q: {}", words.join(" "));
        let chunks = chunk_text(&text, 500, 50);
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn extract_text_reads_plain_text_files() {
        let text = extract_text("notes.txt", "text/plain", b"hello world").unwrap();
        assert_eq!(text, "hello world");
    }

    #[test]
    fn extract_text_rejects_unsupported_type() {
        let err = extract_text("image.png", "image/png", b"\x89PNG").unwrap_err();
        assert!(matches!(err, RagError::UnsupportedFileType(_)));
    }
}
