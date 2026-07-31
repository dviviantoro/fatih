use std::sync::Arc;

use db::DocumentChunkEntity;
use llm::{ChatMessage, GenerationConfig, LlmEngine};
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
const CHUNK_PROMPT: &str = "You are a document analysis assistant. Given a chunk of text, \
respond with ONLY a single JSON object (no markdown fences, no commentary) matching exactly \
this schema: {\"entities\": [{\"text\": string, \"label\": string}], \"topics\": [string, string], \
\"keywords\": [string, string, string], \"summary\": string}. \"entities\" are named entities \
mentioned in the text; \"label\" MUST be exactly one of: PERSON (named individuals), ORG \
(organizations/institutions/companies), GPE (countries/cities/geopolitical locations), DATE \
(date/time references), MONEY (currency amounts) — omit any entity that doesn't clearly fit one \
of these five categories. \"topics\" is 2-3 short high-level theme tags. \"keywords\" is 3-6 \
specific key terms or short phrases from the text (more granular than topics). \"summary\" is \
1-2 sentences. If the text contains none of something, use an empty list.";

const DOCUMENT_PROMPT: &str = "You are a document analysis assistant. Given a list of chunk \
summaries from one document, respond with ONLY a single JSON object (no markdown fences, no \
commentary) matching exactly this schema: {\"summary\": string, \"topics\": [string, string], \
\"keywords\": [string, string, string]}. \"summary\" is a 2-3 sentence overview of the whole \
document. \"topics\" is 2-3 short high-level theme tags. \"keywords\" is 4-8 specific key terms \
or short phrases representative of the whole document.";

async fn run_json_extraction(llm: &Arc<LlmEngine>, system_prompt: &str, input: &str) -> Result<String, RagError> {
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
        .generate_chat_stream(&messages, GenerationConfig::default())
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

/// Extracts entities/topics/summary for a single chunk via the LLM,
/// tolerating malformed JSON by falling back to empty metadata (a
/// per-chunk extraction failure shouldn't fail the whole document's
/// ingestion — the chunk's raw text and embedding are still useful for
/// retrieval even without NER/topics).
pub async fn extract_chunk_metadata(llm: &Arc<LlmEngine>, chunk_text: &str) -> ChunkExtraction {
    let truncated: String = chunk_text.chars().take(4000).collect();
    match run_json_extraction(llm, CHUNK_PROMPT, &truncated).await {
        Ok(raw) => match extract_json_object(&raw).and_then(|j| serde_json::from_str(j).ok()) {
            Some(extraction) => extraction,
            None => {
                tracing::warn!(raw = %raw, "failed to parse chunk metadata JSON from LLM; using empty metadata");
                ChunkExtraction {
                    entities: Vec::new(),
                    topics: Vec::new(),
                    keywords: Vec::new(),
                    summary: String::new(),
                }
            }
        },
        Err(e) => {
            tracing::warn!(error = %e, "chunk metadata extraction LLM call failed; using empty metadata");
            ChunkExtraction {
                entities: Vec::new(),
                topics: Vec::new(),
                keywords: Vec::new(),
                summary: String::new(),
            }
        }
    }
}

/// Extracts a document-level summary/topics from the concatenation of its
/// chunk summaries (architecture.md §6.1 step 5 — NOT the raw full text).
pub async fn extract_document_metadata(
    llm: &Arc<LlmEngine>,
    chunk_summaries: &[String],
) -> DocumentExtraction {
    let joined = chunk_summaries.join("\n");
    let truncated: String = joined.chars().take(6000).collect();
    match run_json_extraction(llm, DOCUMENT_PROMPT, &truncated).await {
        Ok(raw) => match extract_json_object(&raw).and_then(|j| serde_json::from_str(j).ok()) {
            Some(extraction) => extraction,
            None => {
                tracing::warn!(raw = %raw, "failed to parse document metadata JSON from LLM; using fallback");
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
    fn chunk_extraction_defaults_missing_fields() {
        let s = r#"{}"#;
        let parsed: ChunkExtraction = serde_json::from_str(s).unwrap();
        assert!(parsed.entities.is_empty());
        assert!(parsed.topics.is_empty());
        assert_eq!(parsed.summary, "");
    }
}
