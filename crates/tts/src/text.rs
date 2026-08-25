use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::LazyLock;

use ndarray::Array3;
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::TtsError;

pub const AVAILABLE_LANGS: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr",
    "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk",
    "vi", "na",
];

pub fn is_valid_lang(lang: &str) -> bool {
    AVAILABLE_LANGS.contains(&lang)
}

static EMOJI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\x{1F600}-\x{1F64F}\x{1F300}-\x{1F5FF}\x{1F680}-\x{1F6FF}\x{1F700}-\x{1F77F}\x{1F780}-\x{1F7FF}\x{1F800}-\x{1F8FF}\x{1F900}-\x{1F9FF}\x{1FA00}-\x{1FA6F}\x{1FA70}-\x{1FAFF}\x{2600}-\x{26FF}\x{2700}-\x{27BF}\x{1F1E6}-\x{1F1FF}]+")
        .expect("emoji regex is valid")
});
static SPACE_COMMA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r" ,").expect("valid regex"));
static SPACE_PERIOD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r" \.").expect("valid regex"));
static SPACE_BANG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" !").expect("valid regex"));
static SPACE_QMARK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r" \?").expect("valid regex"));
static SPACE_SEMI_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" ;").expect("valid regex"));
static SPACE_COLON_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" :").expect("valid regex"));
static SPACE_APOS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" '").expect("valid regex"));
static EXTRA_SPACE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+").expect("valid regex"));
static ENDS_WITH_PUNCT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"[.!?;:,'"\u{201C}\u{201D}\u{2018}\u{2019})\]}…。」』】〉》›»]$"#)
        .expect("valid regex")
});

/// Normalizes, cleans, and language-tags text for the Supertonic tokenizer.
/// Mirrors the official Rust example's `preprocess_text`.
pub fn preprocess_text(text: &str, lang: &str) -> Result<String, TtsError> {
    if !is_valid_lang(lang) {
        return Err(TtsError::InvalidLanguage(lang.to_string()));
    }

    // Speech normalization runs first, on the raw model output: markdown
    // removed and digits spelled out before anything else touches the string.
    // See `crate::normalize` for why this cannot be left to the system prompt.
    let normalized = crate::normalize::normalize(text, lang);

    let mut text: String = normalized.nfkd().collect();
    text = EMOJI_RE.replace_all(&text, "").to_string();

    let replacements = [
        ("–", "-"),
        ("‑", "-"),
        ("—", "-"),
        ("_", " "),
        ("\u{201C}", "\""),
        ("\u{201D}", "\""),
        ("\u{2018}", "'"),
        ("\u{2019}", "'"),
        ("´", "'"),
        ("`", "'"),
        ("[", " "),
        ("]", " "),
        ("|", " "),
        ("/", " "),
        ("#", " "),
        ("→", " "),
        ("←", " "),
    ];
    for (from, to) in &replacements {
        text = text.replace(from, to);
    }

    for symbol in ["♥", "☆", "♡", "©", "\\"] {
        text = text.replace(symbol, "");
    }

    for (from, to) in [("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, ")] {
        text = text.replace(from, to);
    }

    text = SPACE_COMMA_RE.replace_all(&text, ",").to_string();
    text = SPACE_PERIOD_RE.replace_all(&text, ".").to_string();
    text = SPACE_BANG_RE.replace_all(&text, "!").to_string();
    text = SPACE_QMARK_RE.replace_all(&text, "?").to_string();
    text = SPACE_SEMI_RE.replace_all(&text, ";").to_string();
    text = SPACE_COLON_RE.replace_all(&text, ":").to_string();
    text = SPACE_APOS_RE.replace_all(&text, "'").to_string();

    while text.contains("\"\"") {
        text = text.replace("\"\"", "\"");
    }
    while text.contains("''") {
        text = text.replace("''", "'");
    }
    while text.contains("``") {
        text = text.replace("``", "`");
    }

    text = EXTRA_SPACE_RE.replace_all(&text, " ").to_string();
    text = text.trim().to_string();

    if !text.is_empty() && !ENDS_WITH_PUNCT_RE.is_match(&text) {
        text.push('.');
    }

    Ok(format!("<{lang}>{text}</{lang}>"))
}

fn text_to_unicode_values(text: &str) -> Vec<usize> {
    text.chars().map(|c| c as usize).collect()
}

fn length_to_mask(lengths: &[usize], max_len: usize) -> Array3<f32> {
    let bsz = lengths.len();
    let mut mask = Array3::<f32>::zeros((bsz, 1, max_len));
    for (i, &len) in lengths.iter().enumerate() {
        for j in 0..len.min(max_len) {
            mask[[i, 0, j]] = 1.0;
        }
    }
    mask
}

/// Maps preprocessed text to token ids via the Supertonic unicode indexer.
pub struct UnicodeProcessor {
    indexer: Vec<i64>,
}

impl UnicodeProcessor {
    pub fn load(path: &Path) -> Result<Self, TtsError> {
        let file = File::open(path).map_err(|e| TtsError::TokenizerLoad(e.to_string()))?;
        let reader = BufReader::new(file);
        let indexer: Vec<i64> =
            serde_json::from_reader(reader).map_err(|e| TtsError::TokenizerLoad(e.to_string()))?;
        Ok(Self { indexer })
    }

    /// Tokenizes a single (already-preprocessed) text into ids plus its mask.
    pub fn encode(&self, text: &str) -> (Vec<i64>, Array3<f32>) {
        let unicode_vals = text_to_unicode_values(text);
        let ids: Vec<i64> = unicode_vals
            .iter()
            .map(|&val| self.indexer.get(val).copied().unwrap_or(-1))
            .collect();
        let mask = length_to_mask(&[ids.len()], ids.len());
        (ids, mask)
    }
}
