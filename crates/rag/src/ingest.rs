use std::sync::Arc;

use db::DocumentChunkEntity;
use llm::{Backend, ChatEngine, ChatMessage, GenerationConfig};
use serde::Deserialize;

use crate::RagError;

#[derive(Debug, Clone, Deserialize)]
pub struct ChunkExtraction {
    #[serde(default)]
    pub entities: Vec<DocumentChunkEntity>,
    #[serde(default)]
    pub topics: Vec<String>,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub summary: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DocumentExtraction {
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub topics: Vec<String>,
    #[serde(default)]
    pub keywords: Vec<String>,
}

// Entity labels are a fixed, standard NER taxonomy (not open-ended) so
// `db::get_extracted_metadata` can group them into `GET
// /api/documents/{id}/extracted`'s fixed `ner: {PERSON, ORG, GPE, DATE,
// MONEY}` shape without a lossy free-text-label mapping step.
//
// Defined in `db` (not here) so `db::get_config` can fall back to it without
// a circular dependency on `rag`; re-exported here under its original name.
pub const CHUNK_PROMPT: &str = db::DEFAULT_EXTRACTION_PROMPT;

const DOCUMENT_PROMPT: &str = "You are a document analysis assistant. Given a list of chunk \
summaries from one document, respond with ONLY a single JSON object (no markdown fences, no \
commentary) matching exactly this schema: {\"summary\": string, \"topics\": [string, string], \
\"keywords\": [string, string, string]}. \"summary\" is a 2-3 sentence overview of the whole \
document. \"topics\" is 2-3 short high-level theme tags. \"keywords\" is 4-8 specific key terms \
or short phrases representative of the whole document.";

/// `seed` exists so a retry is not a no-op: `GenerationConfig`'s seed is fixed
/// (1234) for reproducibility, so re-running an identical prompt reproduces
/// the identical unparseable output. Varying it is what makes the second
/// attempt in `extract_chunk_metadata` worth making.
async fn run_json_extraction(
    llm: &Arc<ChatEngine>,
    backend: &Backend,
    system_prompt: &str,
    input: &str,
    seed: u32,
) -> Result<String, RagError> {
    let messages = [
        ChatMessage {
            role: "system".to_string(),
            content: system_prompt.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: input.to_string(),
        },
    ];
    let mut rx = llm
        .generate_chat_stream(
            backend,
            &messages,
            GenerationConfig {
                seed,
                ..GenerationConfig::for_json_extraction()
            },
        )
        .map_err(|e| RagError::Llm(e.to_string()))?;

    let mut full = String::new();
    while let Some(piece) = rx.recv().await {
        full.push_str(&piece.map_err(|e| RagError::Llm(e.to_string()))?);
    }
    Ok(full)
}

/// Finds the first balanced `{...}` object in `s`, tolerating any preamble
/// or trailing text the LLM adds despite being asked for JSON only. Tracks
/// whether we're inside a string literal so braces in quoted values don't
/// throw off the depth count.
///
/// Returns `None` when the object never closes — see [`salvage_json_object`]
/// for what happens then.
fn extract_json_object(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = s.find('{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Repairs a truncated JSON object by closing whatever is still open.
///
/// A generation that hits the token cap mid-object yields something like
/// `{"entities": [{"text": "Jetson", "label": "ORG"}, {"text": "IN` — which
/// `extract_json_object` rejects outright, throwing away a result that was
/// almost entirely usable. Closing the dangling string/array/object turns a
/// total loss into a partial success, which for *metadata* (entities, topics,
/// keywords) is strictly better than nothing.
///
/// Drops a trailing incomplete element rather than trying to guess it, and
/// gives up if there's no `{` at all.
fn salvage_json_object(s: &str) -> Option<String> {
    let start = s.find('{')?;
    let mut out = String::with_capacity(s.len() - start + 8);
    // Closers still owed, innermost last.
    let mut stack: Vec<char> = Vec::new();
    // Byte length of `out`, and the stack depth, at the last point where the
    // text so far was a structurally complete prefix. Both are needed:
    // rewinding the text without rewinding the depth would close containers
    // that the rewind just discarded.
    let mut safe_len = 0usize;
    let mut safe_depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    // True when the previous significant character was `:`, so the next
    // string is an object *value* rather than a key. Truncating right after a
    // key would leave `{"summary"` — valid-looking but unparseable.
    let mut after_colon = false;

    let mark_safe = |out: &String, stack: &Vec<char>, safe_len: &mut usize, safe_depth: &mut usize| {
        *safe_len = out.len();
        *safe_depth = stack.len();
    };

    for ch in s[start..].chars() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
                let is_value = stack.last() == Some(&']') || after_colon;
                if is_value {
                    after_colon = false;
                    mark_safe(&out, &stack, &mut safe_len, &mut safe_depth);
                }
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                out.push(ch);
            }
            '{' | '[' => {
                stack.push(if ch == '{' { '}' } else { ']' });
                after_colon = false;
                out.push(ch);
                // Deliberately *not* marked safe. An empty `{}` is valid JSON
                // but not a valid *element* — rewinding to just after an
                // opener once left a bare `{}` inside an entity array, which
                // then failed to deserialize on a missing required field.
                // Only completed values, commas and closers are safe points.
            }
            '}' | ']' => {
                if stack.last() != Some(&ch) {
                    // Mismatched closer: too malformed to trust.
                    return None;
                }
                stack.pop();
                after_colon = false;
                out.push(ch);
                mark_safe(&out, &stack, &mut safe_len, &mut safe_depth);
                if stack.is_empty() {
                    return Some(out);
                }
            }
            ':' => {
                after_colon = true;
                out.push(ch);
            }
            ',' => {
                after_colon = false;
                out.push(ch);
                mark_safe(&out, &stack, &mut safe_len, &mut safe_depth);
            }
            _ => out.push(ch),
        }
    }

    if stack.is_empty() {
        return None; // nothing was ever opened
    }
    // Rewind to the last complete prefix, drop a now-dangling comma, then
    // close exactly the containers open at that point.
    out.truncate(safe_len);
    while out.ends_with(',') {
        out.pop();
    }
    for closer in stack[..safe_depth.min(stack.len())].iter().rev() {
        out.push(*closer);
    }
    if out.is_empty() {
        return None;
    }
    Some(out)
}

/// Parses the model's reply into `T`, preferring a cleanly balanced object
/// and falling back to repairing a truncated one.
fn parse_extraction<T: for<'de> Deserialize<'de>>(raw: &str) -> Option<T> {
    if let Some(parsed) = extract_json_object(raw).and_then(|j| serde_json::from_str(j).ok()) {
        return Some(parsed);
    }
    let salvaged = salvage_json_object(raw)?;
    match serde_json::from_str(&salvaged) {
        Ok(parsed) => {
            tracing::debug!("recovered metadata from a truncated JSON response");
            Some(parsed)
        }
        Err(_) => None,
    }
}

/// Extracts entities/topics/summary for a single chunk via the LLM,
/// tolerating malformed JSON by falling back to empty metadata (a
/// per-chunk extraction failure shouldn't fail the whole document's
/// ingestion — the chunk's raw text and embedding are still useful for
/// retrieval even without NER/topics).
/// Appends an explicit "write in <language>" instruction to an extraction
/// prompt.
///
/// The prompt already asks for output in the input's language, and a 1.5B
/// model **ignores it** — verified: Indonesian documents kept producing
/// English summaries. Naming the language outright is a far stronger
/// instruction than asking the model to infer it.
///
/// This matters well beyond cosmetics. Document summaries are what the
/// retrieval router matches questions against, so an English summary of an
/// Indonesian document makes Indonesian questions fall *below* the routing
/// threshold — measured here, "Tazakka itu apa?" stopped reaching the
/// knowledge base entirely once its summary was rewritten in English.
///
/// Appended programmatically rather than baked into the default prompt, for
/// the same reason `db::language_directive` is: the prompt is user-editable,
/// and a customized one should still get the language right. `"unknown"`
/// (whatlang could not decide) adds nothing.
fn with_language_directive(prompt: &str, language: &str) -> String {
    let language = language.trim();
    if language.is_empty() || language.eq_ignore_ascii_case("unknown") {
        return prompt.to_string();
    }
    format!(
        "{prompt} IMPORTANT: write \"summary\", \"topics\" and \"keywords\" in {language}, \
         not in English. Leave \"entities\" exactly as they appear in the text."
    )
}

pub async fn extract_chunk_metadata(
    llm: &Arc<ChatEngine>,
    backend: &Backend,
    chunk_text: &str,
    prompt_override: Option<&str>,
    language: &str,
) -> ChunkExtraction {
    let base = prompt_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(CHUNK_PROMPT);
    let prompt = with_language_directive(base, language);
    let prompt = prompt.as_str();
    let truncated: String = chunk_text.chars().take(4000).collect();

    // Retried once, because the failure is usually a *sampling* accident, not
    // an impossible request: the model over-generates keywords, runs into
    // `for_json_extraction`'s token cap, and emits JSON that never closes.
    // A second attempt at a different seed usually lands. Ingestion is a
    // background one-off, so one extra call is cheap — and the alternative is
    // a chunk that is permanently retrieval-only, with no summary or topics
    // in the UI. Measured 5 of 89 chunks failing before this.
    const ATTEMPTS: u32 = 2;
    let mut last_raw = String::new();
    for attempt in 1..=ATTEMPTS {
        // Different seed per attempt — see `run_json_extraction`.
        match run_json_extraction(llm, backend, prompt, &truncated, 1234 + attempt).await {
            Ok(raw) => {
                if let Some(extraction) = parse_extraction::<ChunkExtraction>(&raw) {
                    if attempt > 1 {
                        tracing::info!(attempt, "chunk metadata extraction succeeded on retry");
                    }
                    return extraction;
                }
                last_raw = raw;
            }
            Err(e) => {
                tracing::warn!(error = %e, attempt, "chunk metadata extraction LLM call failed");
            }
        }
    }
    tracing::warn!(
        raw = %last_raw.chars().take(400).collect::<String>(),
        attempts = ATTEMPTS,
        "failed to parse chunk metadata JSON; storing empty metadata (the chunk is still \
         retrievable, it just has no summary/topics)"
    );
    ChunkExtraction {
        entities: Vec::new(),
        topics: Vec::new(),
        keywords: Vec::new(),
        summary: String::new(),
    }
}

/// Extracts a document-level summary/topics from the concatenation of its
/// chunk summaries (architecture.md §6.1 step 5 — NOT the raw full text).
pub async fn extract_document_metadata(
    llm: &Arc<ChatEngine>,
    backend: &Backend,
    chunk_summaries: &[String],
    language: &str,
) -> DocumentExtraction {
    let joined = chunk_summaries.join("\n");
    let truncated: String = joined.chars().take(6000).collect();
    // The document summary is what the retrieval router matches questions
    // against, so getting its language right is not cosmetic — see
    // `with_language_directive`.
    let prompt = with_language_directive(DOCUMENT_PROMPT, language);
    match run_json_extraction(llm, backend, &prompt, &truncated, 1234).await {
        Ok(raw) => match parse_extraction::<DocumentExtraction>(&raw) {
            Some(extraction) => extraction,
            None => {
                tracing::warn!(
                    raw = %raw.chars().take(400).collect::<String>(),
                    "failed to parse document metadata JSON from LLM; using fallback"
                );
                DocumentExtraction {
                    summary: chunk_summaries.first().cloned().unwrap_or_default(),
                    topics: Vec::new(),
                    keywords: Vec::new(),
                }
            }
        },
        Err(e) => {
            tracing::warn!(error = %e, "document metadata extraction LLM call failed; using fallback");
            DocumentExtraction {
                summary: chunk_summaries.first().cloned().unwrap_or_default(),
                topics: Vec::new(),
                keywords: Vec::new(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_json_object_finds_clean_json() {
        let s = r#"{"a": 1, "b": [1,2,3]}"#;
        assert_eq!(extract_json_object(s), Some(s));
    }

    #[test]
    fn extract_json_object_skips_preamble_and_trailing_text() {
        let s = "Sure, here's the JSON:\n{\"a\": 1}\nHope that helps!";
        assert_eq!(extract_json_object(s), Some(r#"{"a": 1}"#));
    }

    #[test]
    fn extract_json_object_handles_nested_braces() {
        let s = r#"{"outer": {"inner": 1}}"#;
        assert_eq!(extract_json_object(s), Some(s));
    }

    #[test]
    fn extract_json_object_ignores_braces_inside_strings() {
        let s = r#"{"text": "a { b } c"}"#;
        assert_eq!(extract_json_object(s), Some(s));
    }

    #[test]
    fn extract_json_object_returns_none_when_no_object_present() {
        assert_eq!(extract_json_object("not json at all"), None);
    }

    #[test]
    fn chunk_extraction_deserializes_expected_schema() {
        let s = r#"{"entities":[{"text":"Jetson","label":"PRODUCT"}],"topics":["hardware"],"summary":"about a device"}"#;
        let parsed: ChunkExtraction = serde_json::from_str(extract_json_object(s).unwrap()).unwrap();
        assert_eq!(parsed.entities.len(), 1);
        assert_eq!(parsed.entities[0].text, "Jetson");
        assert_eq!(parsed.topics, vec!["hardware".to_string()]);
        assert_eq!(parsed.summary, "about a device");
    }

    #[test]
    fn salvage_closes_a_truncated_object() {
        let raw = r#"{"entities": [{"text": "Jetson", "label": "ORG"}], "topics": ["hardware"#;
        let out = salvage_json_object(raw).expect("salvageable");
        let parsed: ChunkExtraction = serde_json::from_str(&out).expect("parses");
        assert_eq!(parsed.entities.len(), 1);
        assert_eq!(parsed.entities[0].text, "Jetson");
    }

    /// The exact shape observed in production before the repetition penalty
    /// existed: a valid prefix followed by an endless repeat cut off by the
    /// token cap. Everything before the cut should survive.
    #[test]
    fn language_directive_names_the_language_explicitly() {
        let out = with_language_directive("BASE.", "Indonesian");
        assert!(out.starts_with("BASE."));
        assert!(out.contains("Indonesian"));
        // Entities are proper nouns — translating them would break the term
        // index, which matches questions against stored entity strings.
        assert!(out.contains("entities"));
    }

    /// whatlang returns "unknown" when it cannot decide. Inventing a language
    /// there would be worse than saying nothing.
    #[test]
    fn language_directive_is_skipped_when_language_is_unknown() {
        assert_eq!(with_language_directive("BASE.", "unknown"), "BASE.");
        assert_eq!(with_language_directive("BASE.", "UNKNOWN"), "BASE.");
        assert_eq!(with_language_directive("BASE.", "  "), "BASE.");
    }

    #[test]
    fn salvage_recovers_the_prefix_of_a_degenerate_repetition() {
        let mut raw = String::from(r#"{"entities": ["#);
        for _ in 0..40 {
            raw.push_str(r#"{"text": "INT8", "label": "MONEY"}, "#);
        }
        raw.push_str(r#"{"text": "INT"#); // truncated mid-token
        let out = salvage_json_object(&raw).expect("salvageable");
        let parsed: ChunkExtraction = serde_json::from_str(&out).expect("parses");
        assert_eq!(parsed.entities.len(), 40, "complete entries must survive");
    }

    #[test]
    fn salvage_drops_a_dangling_comma() {
        let raw = r#"{"topics": ["a", "b"], "#;
        let out = salvage_json_object(raw).expect("salvageable");
        let parsed: ChunkExtraction = serde_json::from_str(&out).expect("parses");
        assert_eq!(parsed.topics, vec!["a".to_string(), "b".to_string()]);
    }

    /// Truncation inside the very first value leaves nothing complete, so
    /// there is honestly nothing to recover — better to say so than to invent
    /// a half-written summary.
    #[test]
    fn salvage_gives_up_when_nothing_is_complete_yet() {
        assert!(salvage_json_object(r#"{"summary": "a partial sen"#).is_none());
    }

    #[test]
    fn salvage_returns_none_without_an_object() {
        assert!(salvage_json_object("no json here").is_none());
        assert!(salvage_json_object("").is_none());
    }

    #[test]
    fn salvage_rejects_mismatched_closers() {
        assert!(salvage_json_object(r#"{"a": [1, 2}"#).is_none());
    }

    #[test]
    fn parse_extraction_prefers_clean_json_over_salvage() {
        let clean = r#"{"topics": ["ok"], "summary": "done"}"#;
        let parsed: ChunkExtraction = parse_extraction(clean).expect("parses");
        assert_eq!(parsed.summary, "done");
    }

    #[test]
    fn parse_extraction_falls_back_to_salvage() {
        let truncated = r#"{"topics": ["ok"], "summary": "don"#;
        let parsed: ChunkExtraction = parse_extraction(truncated).expect("salvaged");
        assert_eq!(parsed.topics, vec!["ok".to_string()]);
    }

    #[test]
    fn json_extraction_config_is_bounded_and_penalized() {
        let c = GenerationConfig::for_json_extraction();
        assert!(c.max_tokens < GenerationConfig::default().max_tokens);
        assert!(c.repeat_penalty > 1.0, "a penalty is what prevents the loop");
    }

    #[test]
    fn chunk_extraction_defaults_missing_fields() {
        let s = r#"{}"#;
        let parsed: ChunkExtraction = serde_json::from_str(s).unwrap();
        assert!(parsed.entities.is_empty());
        assert!(parsed.topics.is_empty());
        assert_eq!(parsed.summary, "");
    }
}
