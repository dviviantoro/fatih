//! Speech-oriented text normalization: the front-end that turns whatever the
//! language model wrote into something a text-to-speech model can actually
//! pronounce.
//!
//! ## Why this exists in code and not in the system prompt
//!
//! The deployed system prompt already forbids all of this, in capitals:
//! *"JANGAN gunakan markdown, simbol (\*, #, -), atau angka (tulis angka
//! menjadi huruf...)"*. The model ignores it. Real replies observed on this
//! device include `"kalau sekarang 14:30 itu berarti..."`, `"Harga 2500000
//! rupiah dibagi 4"`, and a `"1. ...\n2. ..."` numbered list — all three of
//! the things it was told never to produce.
//!
//! That is not a prompt that needs more shouting; it is a job for a
//! deterministic pass. An instruction-following model will comply *most* of
//! the time, and "most of the time" is not a property you can build a voice
//! interface on. Supertonic is a unicode-level model, so digits reach it as
//! literal characters and come out mangled or skipped.
//!
//! ## Scope
//!
//! Number words are implemented for Indonesian and English, the two languages
//! this deployment actually speaks in practice. Other languages pass through
//! untouched: leaving `"42"` alone is wrong, but inventing Indonesian digits
//! for an Arabic sentence is worse.

use std::sync::LazyLock;

use regex::Regex;

/// Markdown emphasis/code markers to strip while keeping their contents:
/// `**bold**`, `*italic*`, `__x__`, `_x_`, `` `code` ``.
static EMPHASIS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\*{1,3}|_{1,3}|`{1,3})(?P<inner>[^*_`\n]+?)(\*{1,3}|_{1,3}|`{1,3})")
        .expect("valid regex")
});
/// A leading `#`/`##`/... heading marker on its own line.
static HEADING_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s{0,3}#{1,6}\s+").expect("valid regex"));
/// A bullet marker at the start of a line: `- `, `* `, `+ `.
static BULLET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s{0,3}[-*+]\s+").expect("valid regex"));
/// An ordered-list marker at the start of a line: `1. `, `2) `.
static ORDERED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s{0,3}\d{1,2}[.)]\s+").expect("valid regex"));
/// `[label](url)` — keep the label, drop the target.
static LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[(?P<label>[^\]]*)\]\([^)]*\)").expect("valid regex"));

/// `14:30`, `09:05:00` — a clock time rather than a ratio.
static TIME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b").expect("valid regex"));
/// Digit groups with thousands separators: `2.500.000` (id) or `2,500,000` (en).
static GROUPED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d{1,3}(?:([.,])\d{3})+\b").expect("valid regex"));
/// A decimal fraction: `3.14` / `3,14`.
static DECIMAL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(\d+)([.,])(\d+)\b").expect("valid regex"));
/// Any remaining run of digits.
static INTEGER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+").expect("valid regex"));
/// A percentage, so `20%` becomes "twenty percent" not "twenty".
static PERCENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?P<n>\d)\s*%").expect("valid regex"));

/// Collapses the newlines a list or paragraph break leaves behind. They are
/// sentence boundaries to the chunker, but as *text* they say nothing.
static NEWLINES_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n+").expect("valid regex"));

/// Whether [`normalize`] knows how to say numbers in this language.
fn has_number_words(lang: &str) -> bool {
    matches!(lang, "id" | "en")
}

/// Rewrites `text` so a unicode-level TTS model can pronounce it: markdown
/// removed, digits spelled out, symbols spoken.
///
/// `lang` is the short Supertonic code (`"id"`, `"en"`, ...). Number expansion
/// only runs for languages with a spell-out implementation; everything else
/// (markdown, symbols, whitespace) applies to all of them.
pub fn normalize(text: &str, lang: &str) -> String {
    let mut out = LINK_RE.replace_all(text, "$label").to_string();
    out = HEADING_RE.replace_all(&out, "").to_string();
    out = ORDERED_RE.replace_all(&out, "").to_string();
    out = BULLET_RE.replace_all(&out, "").to_string();
    out = EMPHASIS_RE.replace_all(&out, "$inner").to_string();

    // A list item ends a thought but usually carries no full stop, so a bare
    // newline would run two items together. A period gives the chunker a
    // sentence boundary and the voice somewhere to breathe.
    out = NEWLINES_RE.replace_all(&out, ". ").to_string();

    if has_number_words(lang) {
        out = PERCENT_RE
            .replace_all(&out, |c: &regex::Captures| {
                format!("{} {}", &c["n"], percent_word(lang))
            })
            .to_string();
        out = TIME_RE
            .replace_all(&out, |c: &regex::Captures| speak_time(c, lang))
            .to_string();
        out = GROUPED_RE
            .replace_all(&out, |c: &regex::Captures| {
                let digits: String = c[0].chars().filter(|c| c.is_ascii_digit()).collect();
                digits.parse::<u64>().map(|n| spell(n, lang)).unwrap_or_else(|_| c[0].to_string())
            })
            .to_string();
        out = DECIMAL_RE
            .replace_all(&out, |c: &regex::Captures| {
                let whole = c[1].parse::<u64>().map(|n| spell(n, lang)).unwrap_or_default();
                // Digits after the point are read one by one, the way people
                // actually say them: "three point one four", not "point
                // fourteen".
                let frac: Vec<String> = c[3]
                    .chars()
                    .filter_map(|d| d.to_digit(10))
                    .map(|d| spell(d as u64, lang))
                    .collect();
                format!("{} {} {}", whole, point_word(lang), frac.join(" "))
            })
            .to_string();
        out = INTEGER_RE
            .replace_all(&out, |c: &regex::Captures| {
                c[0].parse::<u64>().map(|n| spell(n, lang)).unwrap_or_else(|_| c[0].to_string())
            })
            .to_string();
    }

    out
}

fn percent_word(lang: &str) -> &'static str {
    if lang == "id" {
        "persen"
    } else {
        "percent"
    }
}

fn point_word(lang: &str) -> &'static str {
    if lang == "id" {
        "koma"
    } else {
        "point"
    }
}

/// `14:30` -> "empat belas tiga puluh" / "fourteen thirty"; a zero minute
/// reads as o'clock rather than "fourteen zero".
fn speak_time(c: &regex::Captures, lang: &str) -> String {
    let (Ok(h), Ok(m)) = (c[1].parse::<u64>(), c[2].parse::<u64>()) else {
        return c[0].to_string();
    };
    // Out of clock range: not a time, leave it for the integer pass.
    if h > 23 || m > 59 {
        return c[0].to_string();
    }
    let mut s = if lang == "id" {
        format!("pukul {}", spell(h, lang))
    } else {
        spell(h, lang)
    };
    if m > 0 {
        s.push(' ');
        if m < 10 {
            // "empat belas nol lima" / "fourteen oh five"
            s.push_str(if lang == "id" { "nol " } else { "oh " });
        }
        s.push_str(&spell(m, lang));
    } else if lang != "id" {
        s.push_str(" o'clock");
    }
    if let Some(sec) = c.get(3).and_then(|s| s.as_str().parse::<u64>().ok()) {
        if sec > 0 {
            s.push(' ');
            s.push_str(&spell(sec, lang));
        }
    }
    s
}

const ID_ONES: [&str; 10] = [
    "nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
];
const EN_ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const EN_TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn spell(n: u64, lang: &str) -> String {
    if lang == "id" {
        spell_id(n)
    } else {
        spell_en(n)
    }
}

/// Indonesian cardinals.
///
/// The irregular forms are the whole difficulty: 11 is `sebelas` (not "satu
/// belas"), and a leading one contracts — `seratus`/`seribu`, never "satu
/// ratus"/"satu ribu" — while `dua ratus`/`dua ribu` are regular.
fn spell_id(n: u64) -> String {
    match n {
        0..=9 => ID_ONES[n as usize].to_string(),
        10 => "sepuluh".to_string(),
        11 => "sebelas".to_string(),
        12..=19 => format!("{} belas", ID_ONES[(n - 10) as usize]),
        20..=99 => {
            let (tens, rest) = (n / 10, n % 10);
            let head = format!("{} puluh", ID_ONES[tens as usize]);
            if rest == 0 {
                head
            } else {
                format!("{head} {}", spell_id(rest))
            }
        }
        100..=999 => {
            let (hundreds, rest) = (n / 100, n % 100);
            let head = if hundreds == 1 {
                "seratus".to_string()
            } else {
                format!("{} ratus", ID_ONES[hundreds as usize])
            };
            if rest == 0 {
                head
            } else {
                format!("{head} {}", spell_id(rest))
            }
        }
        1_000..=999_999 => {
            let (thousands, rest) = (n / 1_000, n % 1_000);
            let head = if thousands == 1 {
                "seribu".to_string()
            } else {
                format!("{} ribu", spell_id(thousands))
            };
            if rest == 0 {
                head
            } else {
                format!("{head} {}", spell_id(rest))
            }
        }
        1_000_000..=999_999_999 => scale_id(n, 1_000_000, "juta"),
        1_000_000_000..=999_999_999_999 => scale_id(n, 1_000_000_000, "miliar"),
        _ => scale_id(n, 1_000_000_000_000, "triliun"),
    }
}

fn scale_id(n: u64, unit: u64, name: &str) -> String {
    let (count, rest) = (n / unit, n % unit);
    let head = format!("{} {name}", spell_id(count));
    if rest == 0 {
        head
    } else {
        format!("{head} {}", spell_id(rest))
    }
}

fn spell_en(n: u64) -> String {
    match n {
        0..=19 => EN_ONES[n as usize].to_string(),
        20..=99 => {
            let (tens, rest) = (n / 10, n % 10);
            if rest == 0 {
                EN_TENS[tens as usize].to_string()
            } else {
                format!("{}-{}", EN_TENS[tens as usize], EN_ONES[rest as usize])
            }
        }
        100..=999 => scale_en(n, 100, "hundred"),
        1_000..=999_999 => scale_en(n, 1_000, "thousand"),
        1_000_000..=999_999_999 => scale_en(n, 1_000_000, "million"),
        1_000_000_000..=999_999_999_999 => scale_en(n, 1_000_000_000, "billion"),
        _ => scale_en(n, 1_000_000_000_000, "trillion"),
    }
}

fn scale_en(n: u64, unit: u64, name: &str) -> String {
    let (count, rest) = (n / unit, n % unit);
    let head = format!("{} {name}", spell_en(count));
    if rest == 0 {
        head
    } else {
        format!("{head} {}", spell_en(rest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indonesian_irregular_forms() {
        assert_eq!(spell_id(11), "sebelas");
        assert_eq!(spell_id(15), "lima belas");
        assert_eq!(spell_id(21), "dua puluh satu");
        assert_eq!(spell_id(100), "seratus");
        assert_eq!(spell_id(200), "dua ratus");
        assert_eq!(spell_id(1_000), "seribu");
        assert_eq!(spell_id(2_000), "dua ribu");
        assert_eq!(spell_id(1_500), "seribu lima ratus");
    }

    /// The exact figure from a real observed reply.
    #[test]
    fn indonesian_large_number_from_a_real_reply() {
        assert_eq!(spell_id(2_500_000), "dua juta lima ratus ribu");
    }

    #[test]
    fn english_cardinals() {
        assert_eq!(spell_en(0), "zero");
        assert_eq!(spell_en(19), "nineteen");
        assert_eq!(spell_en(42), "forty-two");
        assert_eq!(spell_en(1_000_000), "one million");
    }

    #[test]
    fn strips_markdown_but_keeps_the_words() {
        assert_eq!(normalize("**halo** dan *dunia*", "id"), "halo dan dunia");
        assert_eq!(normalize("# Judul", "id"), "Judul");
        assert_eq!(normalize("- satu item", "id"), "satu item");
        assert_eq!(normalize("[klik di sini](http://x.y)", "id"), "klik di sini");
    }

    /// The numbered-list reply that prompted this module.
    #[test]
    fn ordered_list_becomes_sentences_not_digits() {
        let got = normalize("1. Menjaga jantung\n2. Menurunkan berat", "id");
        assert_eq!(got, "Menjaga jantung. Menurunkan berat");
        assert!(!got.contains('1'), "list markers must not survive as digits");
    }

    #[test]
    fn clock_times_are_spoken_as_times() {
        assert_eq!(normalize("pukul 14:30", "id"), "pukul pukul empat belas tiga puluh");
        assert_eq!(normalize("at 14:05", "en"), "at fourteen oh five");
        assert_eq!(normalize("at 9:00", "en"), "at nine o'clock");
    }

    /// 25:99 is not a clock time; it must fall through to plain integers
    /// rather than being spoken as an impossible hour.
    #[test]
    fn out_of_range_times_fall_back_to_integers() {
        let got = normalize("25:99", "en");
        assert!(got.contains("twenty-five"), "got {got}");
        assert!(!got.contains("o'clock"), "got {got}");
    }

    #[test]
    fn grouped_and_decimal_numbers() {
        assert_eq!(normalize("Rp 2.500.000", "id"), "Rp dua juta lima ratus ribu");
        assert_eq!(normalize("3.14", "en"), "three point one four");
        assert_eq!(normalize("20%", "en"), "twenty percent");
        assert_eq!(normalize("20%", "id"), "dua puluh persen");
    }

    /// Languages without a spell-out must not be given Indonesian numerals.
    #[test]
    fn unsupported_language_leaves_digits_alone() {
        assert_eq!(normalize("42", "ar"), "42");
        // ...but markdown still goes, since that is language-neutral.
        assert_eq!(normalize("**42**", "ar"), "42");
    }

    #[test]
    fn plain_text_is_untouched() {
        let s = "Halo, apa kabar hari ini?";
        assert_eq!(normalize(s, "id"), s);
    }
}
