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

/// Minimum number of detected "Q:" markers before text is treated as
/// Q&A-formatted rather than prose containing a stray "Q:" — see
/// [`qa_entry_starts`].
const MIN_QA_ENTRIES: usize = 3;

/// Byte offsets where a new FAQ/Q&A entry starts (each occurrence of the
/// literal marker `"Q:"`), if there are enough of them clustered together
/// to look like a genuine repeating Q&A structure rather than prose that
/// happens to contain "Q:" once or twice.
///
/// PDF extraction reliably keeps `Q:`/`A:` markers even when it drops
/// other structural cues like horizontal-rule separators (`---`) between
/// entries — verified against a real ingested document (`crates/rag`'s
/// session history investigating a RAG-retrieval failure) whose source PDF
/// literally documented "each entry separated by `---`" for exactly this
/// purpose, but whose *extracted* text had no `---` left in it at all.
fn qa_entry_starts(text: &str) -> Vec<usize> {
    let marker = "Q:";
    let mut starts = Vec::new();
    let mut search_from = 0;
    while let Some(rel) = text[search_from..].find(marker) {
        starts.push(search_from + rel);
        search_from += rel + marker.len();
    }
    if starts.len() < MIN_QA_ENTRIES {
        return Vec::new();
    }
    starts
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
pub fn chunk_text(text: &str, chunk_words: usize, overlap_words: usize) -> Vec<String> {
    let chunk_words = chunk_words.max(1);

    let qa_starts = qa_entry_starts(text);
    if !qa_starts.is_empty() {
        return chunk_by_qa_entries(text, &qa_starts);
    }

    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let step = chunk_words.saturating_sub(overlap_words).max(1);

    let mut chunks = Vec::new();
    let mut start = 0;
    loop {
        let end = (start + chunk_words).min(words.len());
        chunks.push(words[start..end].join(" "));
        if end == words.len() {
            break;
        }
        start += step;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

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
