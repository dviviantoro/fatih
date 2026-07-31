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

    if ext == "pdf" || mime_type == "application/pdf" {
        pdf_extract::extract_text_from_mem(bytes).map_err(|e| RagError::Extraction(e.to_string()))
    } else if ext == "txt" || ext == "md" || mime_type.starts_with("text/") {
        String::from_utf8(bytes.to_vec()).map_err(|e| RagError::Extraction(e.to_string()))
    } else {
        Err(RagError::UnsupportedFileType(mime_type.to_string()))
    }
}

/// Fixed-window word-based chunking with overlap, per `architecture.md`
/// §6.1 ("start with fixed-window for simplicity: ~500 tokens, ~50 token
/// overlap"). Uses whitespace-split words as a token approximation — good
/// enough for chunk-boundary purposes without coupling chunking to a
/// specific tokenizer.
pub fn chunk_text(text: &str, chunk_words: usize, overlap_words: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let chunk_words = chunk_words.max(1);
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
