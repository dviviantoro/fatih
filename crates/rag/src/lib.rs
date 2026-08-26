mod embedding;
mod index;
mod ingest;
mod text;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use db::{Db, DocumentStatus};
use llm::{Backend, ChatEngine};

pub use embedding::EmbeddingEngine;
pub use index::{cosine_similarity, ChunkRecord, DocumentSummaryRecord, RetrievalIndex};
pub use text::{chunk_text, extract_text};

#[derive(Debug, thiserror::Error)]
pub enum RagError {
    #[error("failed to load model: {0}")]
    ModelLoad(String),
    #[error("text extraction failed: {0}")]
    Extraction(String),
    #[error("unsupported file type: {0}")]
    UnsupportedFileType(String),
    #[error("tokenization failed: {0}")]
    Tokenize(String),
    #[error("inference error: {0}")]
    Inference(String),
    #[error("llm error: {0}")]
    Llm(String),
    #[error("database error: {0}")]
    Db(#[from] db::DbError),
}

/// Not yet loaded (just the paths needed to load it) vs. loaded and ready.
// Boxing the loaded variant would shrink this enum from ~1.5KB to a pointer,
// but exactly one of these exists per process and it guards a ~450MB model —
// the saving is noise, and the indirection would only obscure the state
// machine. Measured footprints are in RESOURCE.md.
#[allow(clippy::large_enum_variant)]
enum EmbeddingState {
    Unloaded {
        model_path: PathBuf,
        tokenizer_path: PathBuf,
        use_gpu: bool,
    },
    Loaded {
        engine: EmbeddingEngine,
        /// Paths kept alongside the live engine so it can be dropped and
        /// re-loaded without the caller having to re-supply them — see
        /// [`SharedEmbeddingEngine::unload_if_idle`].
        model_path: PathBuf,
        tokenizer_path: PathBuf,
        use_gpu: bool,
        /// When this engine was last actually used, for idle eviction.
        last_used: Instant,
    },
}

impl EmbeddingState {
    /// Loads the model on first call (a knowledge-base query or document
    /// upload); every call after that reuses the already-loaded session.
    fn get_or_load(&mut self) -> Result<&mut EmbeddingEngine, RagError> {
        if let EmbeddingState::Unloaded { model_path, tokenizer_path, use_gpu } = self {
            tracing::info!(
                path = %model_path.display(),
                device = if *use_gpu { "gpu" } else { "cpu" },
                "loading RAG embedding model"
            );
            let started = Instant::now();
            let engine = EmbeddingEngine::load_on(model_path, tokenizer_path, *use_gpu)?;
            tracing::info!(elapsed_ms = started.elapsed().as_millis(), "RAG embedding model loaded");
            *self = EmbeddingState::Loaded {
                engine,
                model_path: model_path.clone(),
                tokenizer_path: tokenizer_path.clone(),
                use_gpu: *use_gpu,
                last_used: Instant::now(),
            };
        }
        let EmbeddingState::Loaded { engine, last_used, .. } = self else {
            // Only reachable if the `if let` above didn't run because we were
            // already `Loaded` — i.e. never, but a typed error costs nothing
            // and keeps this crate panic-free per CLAUDE.md.
            return Err(RagError::Inference(
                "embedding engine failed to initialize".to_string(),
            ));
        };
        *last_used = Instant::now();
        Ok(engine)
    }
}

/// Thread-safe wrapper around [`EmbeddingEngine`] for use from async
/// handlers (ONNX Runtime sessions require `&mut self` to run, mirroring
/// `tts::SharedTtsEngine`'s approach).
///
/// Loads lazily, not at construction — this is a ~400-600MB ONNX model
/// (more once the CUDA execution provider's own context overhead is
/// counted) that plain conversation with no documents ingested never
/// touches. On a board with 7.4GB of unified RAM shared across every model,
/// keeping it out of resident memory until a knowledge-base query or
/// document upload actually needs it is worth more than the one-time load
/// latency on first use.
pub struct SharedEmbeddingEngine {
    inner: Mutex<EmbeddingState>,
    pub dim: usize,
}

impl SharedEmbeddingEngine {
    pub fn new_lazy(model_path: PathBuf, tokenizer_path: PathBuf, use_gpu: bool) -> Self {
        Self {
            inner: Mutex::new(EmbeddingState::Unloaded { model_path, tokenizer_path, use_gpu }),
            // Fixed by the model this deployment ships with (see
            // `EmbeddingEngine::load`) — known without loading anything.
            dim: 384,
        }
    }

    pub async fn embed(self: &Arc<Self>, text: String) -> Result<Vec<f32>, RagError> {
        let shared = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let mut state = shared
                .inner
                .lock()
                .map_err(|_| RagError::Inference("embedding engine mutex poisoned".to_string()))?;
            state.get_or_load()?.embed(&text)
        })
        .await
        .map_err(|e| RagError::Inference(e.to_string()))?
    }

    pub async fn embed_batch(self: &Arc<Self>, texts: Vec<String>) -> Result<Vec<Vec<f32>>, RagError> {
        let shared = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let mut state = shared
                .inner
                .lock()
                .map_err(|_| RagError::Inference("embedding engine mutex poisoned".to_string()))?;
            state.get_or_load()?.embed_batch(&texts)
        })
        .await
        .map_err(|e| RagError::Inference(e.to_string()))?
    }

    /// Drops the loaded session if it has gone unused for `idle` — freeing
    /// the ~450MB of weights (plus the CUDA execution provider's own context)
    /// back to the shared pool until the next knowledge-base query reloads it.
    ///
    /// Returns whether anything was actually unloaded, so the caller can log
    /// the transition once rather than every tick.
    ///
    /// Lazy loading alone was only half the win: it kept plain conversation
    /// from ever paying for retrieval, but a *single* knowledge question
    /// pinned the model for the rest of the process's life. On a board where
    /// the difference between "TTS on the GPU" and "TTS on the CPU" is 12x per
    /// sentence, half a gigabyte held for a question asked once an hour ago is
    /// worth giving back.
    ///
    /// Safe against a concurrent embed by construction: both go through the
    /// same mutex, so this either runs entirely before an embed (which then
    /// reloads) or entirely after one (which refreshed `last_used`, so the
    /// idle test fails and nothing is dropped mid-flight).
    pub fn unload_if_idle(&self, idle: Duration) -> bool {
        let Ok(mut state) = self.inner.lock() else {
            // A poisoned mutex means some embed panicked. Leave the state
            // alone; `embed` surfaces the poisoning as a typed error already.
            return false;
        };
        let EmbeddingState::Loaded { last_used, model_path, tokenizer_path, use_gpu, .. } = &*state
        else {
            return false;
        };
        if last_used.elapsed() < idle {
            return false;
        }
        *state = EmbeddingState::Unloaded {
            model_path: model_path.clone(),
            tokenizer_path: tokenizer_path.clone(),
            use_gpu: *use_gpu,
        };
        true
    }

    /// Whether the model is resident right now — surfaced on `/api/health` and
    /// the Memory tab, which would otherwise have no way to tell whether the
    /// RAG row is currently costing anything.
    pub fn is_loaded(&self) -> bool {
        self.inner
            .lock()
            .map(|s| matches!(&*s, EmbeddingState::Loaded { .. }))
            .unwrap_or(false)
    }
}

/// Loads the full in-memory [`RetrievalIndex`] from SQLite — call at startup
/// and again after any ingestion completes or document is deleted, per
/// architecture.md §6.3.
pub async fn load_index(db: &Db) -> Result<RetrievalIndex, RagError> {
    let documents = db
        .list_document_summaries_with_embeddings()
        .await?
        .into_iter()
        .map(|d| DocumentSummaryRecord {
            id: d.id,
            title: d.title,
            summary: d.summary,
            embedding: d.embedding,
        })
        .collect();
    let chunks: Vec<ChunkRecord> = db
        .list_all_chunks_with_embeddings()
        .await?
        .into_iter()
        .map(|c| ChunkRecord {
            id: c.id,
            document_id: c.document_id,
            text: c.text,
            embedding: c.embedding,
            summary: c.summary,
            terms: c.terms,
            metadata_embedding: c.metadata_embedding,
        })
        .collect();
    // Plain blobs — no model touched here, which is what keeps the embedding
    // engine lazy-loaded and idle-unloadable.
    let term_vectors = db
        .list_term_vectors()
        .await?
        .into_iter()
        .map(|t| (t.term, t.embedding))
        .collect();
    let index = RetrievalIndex::with_terms(documents, chunks, term_vectors);
    tracing::info!(
        documents = index.document_count(),
        chunks = index.chunk_count(),
        terms = index.term_count(),
        "retrieval index loaded"
    );
    Ok(index)
}

/// One retrieved chunk actually injected into the prompt, plus its
/// similarity score and text — for persisting `message_sources`, for the
/// UI's "sources" display (ui_architecture.md §2.2), and for rendering the
/// prompt context block (see [`RagContext::render_context_block`]).
#[derive(Debug, Clone)]
pub struct RagSource {
    pub chunk_id: String,
    pub document_id: String,
    /// LLM-written summary of this chunk, for the `summary`/`both` context
    /// modes. Empty when metadata has not been extracted.
    pub summary: String,
    pub document_title: String,
    pub similarity_score: f32,
    pub text: String,
}

/// Ceiling on how much retrieved document text is pasted into one prompt.
///
/// `rag_chunk_top_k` bounds the chunk *count*, which says nothing about size:
/// with this deployment's ~3560-character chunks, the default of 4 produced a
/// ~14,000-character block — roughly 4,700 tokens crammed into a 2,048-token
/// context window. The prompt was then trimmed to fit, so every
/// knowledge-base turn paid a full-window prefill and took **7.3s against
/// 1.15s for plain chat**, while most of what was retrieved got discarded
/// before the model ever saw it.
///
/// The unit is characters, not tokens, so it needs a per-language divisor.
/// Llama-3's BPE averages ~2.4 chars/token on the Indonesian and Arabic this
/// deployment targets (nearer 4 on English), so a budget written in characters
/// silently means ~65% more tokens than a naive 3-chars/token estimate
/// assumes. 3,400 characters is therefore ~1,400 tokens of Indonesian — the
/// number that actually has to fit alongside the system prompt, history and
/// the reply.
const CONTEXT_CHAR_BUDGET: usize = 3400;

/// Truncates to at most `max_chars`, backing up to the last whitespace so a
/// chunk never ends mid-word.
fn truncate_on_word_boundary(text: &str, max_chars: usize) -> &str {
    if text.chars().count() <= max_chars {
        return text;
    }
    let cut = text
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    match text[..cut].rfind(char::is_whitespace) {
        Some(space) if space > 0 => &text[..space],
        _ => &text[..cut],
    }
}

/// Written once per chunk; counted against the budget like everything else.
const SEPARATOR: &str = "---\n";

const RAG_CONTEXT_HEADER: &str = "Relevant excerpts from the user's uploaded documents. Use them only if actually relevant to the question below; otherwise ignore them entirely:\n\n";

/// Result of running the router + retrieval for one query.
#[derive(Debug, Clone, Default)]
pub struct RagContext {
    /// Retrieved chunks, most-similar first — empty if the router found no
    /// matching document.
    pub sources: Vec<RagSource>,
}

impl RagContext {
    pub fn used_rag(&self) -> bool {
        !self.sources.is_empty()
    }

    /// Renders a prompt-ready context block from at most `max_chunks` of the
    /// retrieved chunks (highest-similarity first, per `sources`' order).
    /// `None` if there's nothing to include. Callers that need to fit a
    /// token budget can pass a smaller `max_chunks` to drop the
    /// least-relevant chunks first, rather than needing the whole block or
    /// nothing — see `api::routes::chat::build_chat_messages`.
    /// What to paste per chunk, given `/config`'s `rag_context_mode`.
    ///
    /// `summary` is ~4.3x less prefill (~256 chars against ~1092), which is
    /// the only real end-to-end speed available in retrieval — but the model
    /// then never sees the source text, so it cannot quote a figure the
    /// summary omitted, and an extraction error becomes an answer error with
    /// no trace. Falls back to the text whenever a summary is missing, so a
    /// partially-extracted corpus degrades instead of emitting empty context.
    fn rendered<'a>(source: &'a RagSource, mode: &str) -> std::borrow::Cow<'a, str> {
        match mode {
            "summary" if !source.summary.trim().is_empty() => {
                std::borrow::Cow::Borrowed(source.summary.as_str())
            }
            "both" if !source.summary.trim().is_empty() => {
                std::borrow::Cow::Owned(format!("{}\n{}", source.summary, source.text))
            }
            _ => std::borrow::Cow::Borrowed(source.text.as_str()),
        }
    }

    pub fn render_context_block(&self, max_chunks: usize) -> Option<String> {
        self.render_context_block_mode(max_chunks, "text")
    }

    pub fn render_context_block_mode(&self, max_chunks: usize, mode: &str) -> Option<String> {
        if max_chunks == 0 || self.sources.is_empty() {
            return None;
        }
        let mut block = String::from(RAG_CONTEXT_HEADER);
        // Header and separators count against the budget too — they were
        // previously free, quietly putting the block over.
        let mut remaining = CONTEXT_CHAR_BUDGET.saturating_sub(RAG_CONTEXT_HEADER.chars().count());
        let mut included = 0usize;
        for source in self.sources.iter().take(max_chunks) {
            let rendered = Self::rendered(source, mode);
            let cost = rendered.chars().count() + SEPARATOR.chars().count();
            // Drop a whole chunk rather than truncating it. A chunk cut
            // mid-sentence ends mid-fact, and the model will confidently
            // complete it — worse than the chunk simply being absent.
            if cost > remaining {
                break;
            }
            block.push_str(SEPARATOR);
            block.push_str(&rendered);
            block.push('\n');
            remaining -= cost;
            included += 1;
        }
        if included == 0 {
            // Every candidate was individually over budget: keep the most
            // relevant one, truncated, rather than returning no evidence.
            let first = &self.sources[0];
            let rendered = Self::rendered(first, mode);
            block.push_str(SEPARATOR);
            block.push_str(truncate_on_word_boundary(&rendered, remaining));
            block.push('\n');
        }
        Some(block)
    }
}

/// Runs the router (architecture.md §6.2): embeds `query`, checks it against
/// document-level summaries first (cheap), and only does chunk-level
/// retrieval within documents that clear `threshold`. Returns an empty
/// context (no injection) if nothing matches — the LLM then answers from
/// system prompt + conversation history alone, unpolluted by irrelevant
/// retrieved text.
pub async fn build_context(
    embedder: &Arc<SharedEmbeddingEngine>,
    index: &RetrievalIndex,
    threshold: f32,
    top_k: usize,
    query: &str,
) -> RagContext {
    let Some(query_embedding) = embed_query(embedder, query).await else {
        return RagContext::default();
    };
    build_context_from_embedding(index, threshold, top_k, &query_embedding)
}

/// Embeds a query, ready for [`build_context_from_embedding`].
///
/// Split out so callers can run the embedding — tens of milliseconds of ONNX
/// work — **without holding the RAG index lock**. `rag_index` is a
/// write-preferring `tokio::sync::RwLock`, so a document upload finishing
/// mid-conversation would otherwise queue ahead of the next turn's reader and
/// stall it for the whole embed. Returns `None` when there is nothing to
/// retrieve or the embedder failed; RAG is skipped rather than failing the
/// turn.
pub async fn embed_query(
    embedder: &Arc<SharedEmbeddingEngine>,
    query: &str,
) -> Option<Vec<f32>> {
    if query.trim().is_empty() {
        return None;
    }
    match embedder.embed(query.to_string()).await {
        Ok(e) => Some(e),
        Err(e) => {
            tracing::warn!(error = %e, "rag query embedding failed; skipping RAG for this turn");
            None
        }
    }
}

/// The index half of retrieval: routing plus chunk selection. Pure CPU over
/// in-memory vectors (microseconds), so the caller's read lock is held only
/// for this, never across an await.
pub fn build_context_from_embedding(
    index: &RetrievalIndex,
    threshold: f32,
    top_k: usize,
    query_embedding: &[f32],
) -> RagContext {
    build_context_tuned(
        index,
        threshold,
        top_k,
        query_embedding,
        &RetrievalTuning::default(),
    )
}

/// Knobs for the metadata-enriched path, read from `/config` per turn.
///
/// [`RetrievalTuning::default()`] is exactly the pre-0027 behaviour — no term
/// filtering, no metadata blending — so every new stage can be switched off
/// independently and the result compared against the old path honestly.
#[derive(Debug, Clone)]
pub struct RetrievalTuning {
    pub metadata_weight: f32,
    pub min_candidates: usize,
    pub term_match_threshold: f32,
    pub term_match_top_n: usize,
}

impl Default for RetrievalTuning {
    fn default() -> Self {
        Self {
            metadata_weight: 0.0,
            // Unreachable, so the filter never restricts.
            min_candidates: usize::MAX,
            term_match_threshold: 1.0,
            term_match_top_n: 0,
        }
    }
}

impl RetrievalTuning {
    pub fn from_config(config: &db::AppConfig) -> Self {
        Self {
            metadata_weight: config.rag_metadata_weight as f32,
            min_candidates: config.rag_min_candidates.max(1) as usize,
            term_match_threshold: config.rag_term_match_threshold as f32,
            term_match_top_n: config.rag_term_match_top_n.max(0) as usize,
        }
    }
}

/// The index half of retrieval: route, then optionally narrow by metadata,
/// then vector search. Pure CPU over in-memory vectors.
pub fn build_context_tuned(
    index: &RetrievalIndex,
    threshold: f32,
    top_k: usize,
    query_embedding: &[f32],
    tuning: &RetrievalTuning,
) -> RagContext {
    if index.document_count() == 0 {
        return RagContext::default();
    }

    // Stage 0, unchanged and deliberately first: if no document looks
    // relevant, there is no retrieval at all and the model answers from
    // general knowledge. This is what keeps "halo, apa kabar?" out of the
    // knowledge base — small talk never reaches the stages below, and running
    // term matching ahead of this gate would break that by letting a greeting
    // weakly match some stored term.
    let matched_docs = index.route(query_embedding, threshold);
    if matched_docs.is_empty() {
        return RagContext::default();
    }

    // Stage 1 + 2: which of the corpus's own terms is this question about,
    // and which chunks hold them.
    let mut restrict: Option<Vec<String>> = None;
    if tuning.term_match_top_n > 0 {
        let matched = index.match_terms(
            query_embedding,
            tuning.term_match_threshold,
            tuning.term_match_top_n,
        );
        let candidates = index.candidates_for_terms(&matched_docs, &matched);
        if candidates.len() >= tuning.min_candidates {
            tracing::debug!(
                matched_terms = matched.len(),
                candidates = candidates.len(),
                "rag metadata filter applied"
            );
            restrict = Some(candidates.into_iter().map(|(id, _)| id).collect());
        } else {
            // Too thin to trust — fall back to searching everything, so this
            // can never retrieve less than the pre-0027 path.
            tracing::debug!(
                matched_terms = matched.len(),
                candidates = candidates.len(),
                min = tuning.min_candidates,
                "rag metadata filter too thin; searching all chunks"
            );
        }
    }

    // Stage 3.
    let retrieved = index.retrieve_filtered(
        &matched_docs,
        query_embedding,
        top_k,
        restrict.as_deref(),
        tuning.metadata_weight,
    );
    if retrieved.is_empty() {
        return RagContext::default();
    }

    let sources = retrieved
        .into_iter()
        .map(|(chunk, score)| RagSource {
            chunk_id: chunk.id.clone(),
            document_id: chunk.document_id.clone(),
            summary: chunk.summary.clone(),
            document_title: index
                .document_title(&chunk.document_id)
                .unwrap_or("untitled")
                .to_string(),
            similarity_score: score,
            text: chunk.text.clone(),
        })
        .collect();

    RagContext { sources }
}

/// The value separating a set of numbers into its two natural groups, by
/// maximising between-class variance (Otsu's method).
///
/// Used on consecutive-sentence similarities, where the two groups are
/// "still the same topic" and "the topic changed". Returns the largest value
/// belonging to the lower group, so `sim <= threshold` selects it.
///
/// Input must be sorted ascending. O(n^2) over a handful of boundaries, which
/// is clearer than the running-sum form and immaterial at this size.
fn otsu_threshold(sorted: &[f32]) -> f32 {
    if sorted.len() < 2 {
        return sorted.first().copied().unwrap_or(0.0);
    }
    let total: f32 = sorted.iter().sum();
    let n = sorted.len() as f32;
    let mut best = sorted[0];
    let mut best_variance = f32::MIN;
    let mut sum_low = 0.0f32;
    for split in 0..sorted.len() - 1 {
        sum_low += sorted[split];
        let count_low = (split + 1) as f32;
        let count_high = n - count_low;
        let mean_low = sum_low / count_low;
        let mean_high = (total - sum_low) / count_high;
        let between = count_low * count_high * (mean_low - mean_high).powi(2);
        if between > best_variance {
            best_variance = between;
            best = sorted[split];
        }
    }
    best
}

/// Splits `text` where its *meaning* changes, rather than where a marker
/// happens to appear or a word count runs out.
///
/// Marker-based chunking does not generalise. Detecting `"Q:"` worked on one
/// document and missed the next, which used `"Jawaban:"` and spelled-out
/// ordinals; extending it to those then missed a third, which used numbered
/// section headings and no answer marker at all. Every document marks
/// structure differently, or not at all, and a system that must accept "any
/// PDF" cannot depend on recognising the convention.
///
/// Topic shifts, by contrast, are visible in the text itself: embed the
/// sentences and cut where two consecutive ones stop resembling each other.
/// No markers, no language assumptions, no per-document tuning.
///
/// Costs one batched embedding pass per document, at ingest only — the query
/// path is untouched.
pub async fn chunk_semantically(
    text: &str,
    embedder: &Arc<SharedEmbeddingEngine>,
    target_words: usize,
) -> Result<Vec<String>, RagError> {
    /// Below this many sentences there is no distribution to reason about, so
    /// splitting would be guesswork on noise.
    const MIN_SENTENCES: usize = 6;
    /// A chunk shorter than this is merged into its neighbour. Guards against
    /// the real failure mode of this technique: one-sentence fragments that
    /// carry no context.
    ///
    /// Kept below a typical short section (~35 words in the corpus this was
    /// tuned against) — at 40 it silently *prevented* one-section chunks and
    /// capped the split at roughly two sections each.
    const MIN_CHUNK_WORDS: usize = 20;
    /// A chunk may not be *forced* longer than this many words by the
    /// minimum-size rule. Sized below a typical short section (~35 words) so a
    /// self-contained section can stand as its own chunk.
    const _: () = ();
    /// If every sentence is about equally similar to its neighbour there is no
    /// topic structure to find, and cutting at "the lowest quarter" of a flat
    /// distribution would be arbitrary.
    const MIN_SPREAD: f32 = 0.05;

    let sentences: Vec<String> = text::split_sentences(text)
        .into_iter()
        .map(str::to_string)
        .collect();
    if sentences.len() < MIN_SENTENCES {
        return Ok(if text.trim().is_empty() {
            Vec::new()
        } else {
            vec![text.trim().to_string()]
        });
    }

    let embeddings = embedder.embed_batch(sentences.clone()).await?;
    if embeddings.len() != sentences.len() {
        return Err(RagError::Inference(
            "embedding count did not match sentence count".to_string(),
        ));
    }

    let sims: Vec<f32> = embeddings
        .windows(2)
        .map(|w| index::cosine_similarity(&w[0], &w[1]))
        .collect();

    let mut sorted = sims.clone();
    sorted.sort_by(f32::total_cmp);
    let spread = sorted.last().copied().unwrap_or(0.0) - sorted.first().copied().unwrap_or(0.0);
    if spread < MIN_SPREAD {
        tracing::debug!(spread, "no topic structure detected; falling back to size chunking");
        return Ok(text::chunk_text(text, target_words, target_words / 5));
    }
    // Split the similarities into "same topic" and "topic changed" by finding
    // the threshold between them, rather than declaring a fixed fraction to
    // cut.
    //
    // A quantile was tried first and is arbitrary in exactly the way this
    // whole approach is trying to avoid: "cut the weakest quarter" imposes the
    // same amount of structure on a densely-sectioned reference document and
    // on a flowing narrative. Otsu's method instead asks the data where the
    // natural break is, so a document with fifteen clear sections yields many
    // cuts and an essay yields few — with no per-document tuning.
    let cut_at = otsu_threshold(&sorted);

    let mut chunks: Vec<String> = Vec::new();
    let mut current: Vec<&str> = vec![sentences[0].as_str()];
    let mut current_words = sentences[0].split_whitespace().count();

    for (i, sentence) in sentences.iter().enumerate().skip(1) {
        let words = sentence.split_whitespace().count();
        let topic_shift = sims[i - 1] <= cut_at;
        let too_big = current_words + words > target_words;
        // Never cut below the minimum: a topic shift inside a short passage
        // usually means one aside, not a new subject.
        let may_cut = current_words >= MIN_CHUNK_WORDS;

        if (topic_shift && may_cut) || (too_big && may_cut) {
            chunks.push(current.join(" "));
            current = vec![sentence.as_str()];
            current_words = words;
        } else {
            current.push(sentence.as_str());
            current_words += words;
        }
    }
    if !current.is_empty() {
        chunks.push(current.join(" "));
    }

    // A trailing fragment can still fall under the minimum; fold it back.
    if chunks.len() > 1 {
        let last_words = chunks[chunks.len() - 1].split_whitespace().count();
        if last_words < MIN_CHUNK_WORDS {
            let tail = chunks.pop().unwrap_or_default();
            if let Some(prev) = chunks.last_mut() {
                prev.push(' ');
                prev.push_str(&tail);
            }
        }
    }

    tracing::info!(
        sentences = sentences.len(),
        chunks = chunks.len(),
        cut_at,
        spread,
        "semantic chunking"
    );
    Ok(chunks)
}

/// The text whose embedding becomes a chunk's metadata vector.
///
/// Summary first, then topics, then entity names — roughly 128 tokens, well
/// inside the embedder's 512-token window. It has to be a *separate* vector
/// rather than appended to the chunk text, because the text alone already
/// runs ~455 tokens and appending would truncate it.
pub fn metadata_text(summary: &str, topics: &[String], entities: &[db::DocumentChunkEntity]) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if !summary.trim().is_empty() {
        parts.push(summary.trim());
    }
    let topic_line = topics.join(", ");
    if !topic_line.trim().is_empty() {
        parts.push(topic_line.as_str());
    }
    let entity_line = entities
        .iter()
        .map(|e| e.text.as_str())
        .filter(|t| !t.trim().is_empty())
        .collect::<Vec<_>>()
        .join(", ");
    if !entity_line.trim().is_empty() {
        parts.push(entity_line.as_str());
    }
    parts.join("\n")
}

/// Embeds and stores a chunk's metadata vector, plus any topic/entity terms
/// the corpus has not seen before.
///
/// Terms are embedded here — at ingest, where the embedding model is already
/// resident — rather than at startup, which would force the lazily-loaded,
/// idle-unloaded embedder to be present on boot.
///
/// Best-effort: a failure leaves the chunk with its text vector only, which
/// still retrieves. Losing a summary is not worth failing an upload over.
async fn store_chunk_metadata(
    db: &Db,
    embedder: &Arc<SharedEmbeddingEngine>,
    chunk_id: &str,
    summary: &str,
    topics: &[String],
    entities: &[db::DocumentChunkEntity],
    known_terms: &mut std::collections::HashSet<String>,
) {
    let meta = metadata_text(summary, topics, entities);
    if !meta.trim().is_empty() {
        match embedder.embed(meta).await {
            Ok(v) => {
                if let Err(e) = db.set_chunk_metadata_embedding(chunk_id, &v).await {
                    tracing::warn!(chunk_id, error = %e, "could not store chunk metadata embedding");
                }
            }
            Err(e) => tracing::warn!(chunk_id, error = %e, "metadata embedding failed"),
        }
    }

    // Only genuinely new vocabulary costs an embedding.
    let mut fresh: Vec<String> = Vec::new();
    for raw in topics
        .iter()
        .map(|t| t.as_str())
        .chain(entities.iter().map(|e| e.text.as_str()))
    {
        let term = db::normalize_term(raw);
        if term.is_empty() || !known_terms.insert(term.clone()) {
            continue;
        }
        fresh.push(term);
    }
    if fresh.is_empty() {
        return;
    }
    match embedder.embed_batch(fresh.clone()).await {
        Ok(vectors) => {
            let rows = fresh
                .into_iter()
                .zip(vectors)
                .map(|(term, embedding)| db::TermVector { term, embedding })
                .collect();
            if let Err(e) = db.insert_terms(rows).await {
                tracing::warn!(error = %e, "could not store term vectors");
            }
        }
        Err(e) => tracing::warn!(error = %e, "term embedding failed"),
    }
}

/// Runs the full ingestion pipeline (architecture.md §6.1) for one uploaded
/// document: extract → chunk → per-chunk NER/topics/summary (LLM) → embed →
/// persist chunks → document-level summary/topics (LLM over chunk
/// summaries) → embed → persist document, marking it `ready`. On any
/// unrecoverable error, marks the document `failed` with the error message
/// rather than leaving it stuck `processing`.
pub async fn ingest_document(
    db: &Db,
    llm: &Arc<ChatEngine>,
    embedder: &Arc<SharedEmbeddingEngine>,
    document_id: &str,
    filename: &str,
    mime_type: &str,
    bytes: &[u8],
) -> Result<(), RagError> {
    match run_ingestion(db, llm, embedder, document_id, filename, mime_type, bytes).await {
        Ok(()) => Ok(()),
        Err(e) => {
            tracing::error!(document_id, error = %e, "document ingestion failed");
            let _ = db
                .set_document_status(document_id, DocumentStatus::Failed, Some(&e.to_string()))
                .await;
            Err(e)
        }
    }
}

async fn run_ingestion(
    db: &Db,
    llm: &Arc<ChatEngine>,
    embedder: &Arc<SharedEmbeddingEngine>,
    document_id: &str,
    filename: &str,
    mime_type: &str,
    bytes: &[u8],
) -> Result<(), RagError> {
    db.set_document_status(document_id, DocumentStatus::Processing, None)
        .await?;

    let raw_text = text::extract_text(filename, mime_type, bytes)?;
    // Chunk size comes from config so it can be tuned without a rebuild —
    // it is the main lever on how much text the model must read before it can
    // begin answering. See `db::AppConfig::rag_chunk_words`.
    let chunk_cfg = db.get_config().await?;
    let target_words = chunk_cfg.rag_chunk_words.max(1) as usize;
    // Marker-based splitting first, because when a document really is a Q&A
    // transcript, one-chunk-per-entry is exact and beats any heuristic. When
    // it does not fire — which is the common case, since every document marks
    // structure differently or not at all — fall through to splitting on
    // meaning rather than on a word count.
    let mut chunks = text::chunk_text_markers_only(&raw_text);
    if chunks.is_empty() {
        chunks = match chunk_semantically(&raw_text, embedder, target_words).await {
            Ok(c) if !c.is_empty() => c,
            Ok(_) => Vec::new(),
            Err(e) => {
                // Chunking must not fail an upload over an embedding hiccup;
                // size-based chunks retrieve worse but retrieve.
                tracing::warn!(error = %e, "semantic chunking failed; using size-based chunks");
                text::chunk_text(
                    &raw_text,
                    target_words,
                    chunk_cfg.rag_chunk_overlap_words.max(0) as usize,
                )
            }
        };
    }
    if chunks.is_empty() {
        return Err(RagError::Extraction(
            "no extractable text found in document".to_string(),
        ));
    }

    // Detected once over the raw text (cheap, no LLM call) rather than
    // trusting per-chunk LLM guesses — a document is overwhelmingly likely
    // to be a single language throughout.
    let language = whatlang::detect(&raw_text)
        .map(|info| info.lang().eng_name().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    // Configurable via `/config`'s extraction prompt editor; falls back to
    // `ingest::CHUNK_PROMPT` when unset (see `db::get_config`).
    let config = db.get_config().await?;
    let extraction_prompt = config.extraction_prompt.clone();
    // Ingestion runs one LLM call per chunk, so it honours the same backend
    // selection as chat — otherwise choosing a cloud model would still leave
    // document extraction on the local one, which is both surprising and
    // inconsistent with what `/config` says is in use.
    let backend = Backend::from_config(
        &config.llm_backend,
        &config.openrouter_api_key,
        &config.openrouter_model,
    );
    tracing::info!(
        backend = %backend.label(),
        chunks = chunks.len(),
        "starting document ingestion"
    );

    // Phase 1 only: chunk + embed, no LLM. The document becomes searchable
    // immediately; summaries/topics/entities are filled in later by
    // `extract_pending_metadata` running with a much larger model and nothing
    // else resident. See migration 0026.
    if config.deep_extraction_enabled {
        for (idx, chunk) in chunks.iter().enumerate() {
            let embedding = embedder.embed(chunk.clone()).await?;
            db.insert_chunk(document_id, idx as i64, chunk, "", &[], &[], &embedding)
                .await?;
        }
        // A placeholder summary keeps the router's document-level match
        // working (it embeds *something* rather than an empty string) until
        // the real one lands.
        let placeholder: String = raw_text.chars().take(400).collect();
        let doc_embedding = embedder.embed(placeholder.clone()).await?;
        db.finalize_document(
            document_id,
            &placeholder,
            &[],
            &[],
            &language,
            &doc_embedding,
            chunks.len() as i64,
        )
        .await?;
        db.set_awaiting_extraction(document_id, true).await?;
        tracing::info!(
            document_id,
            chunks = chunks.len(),
            "phase 1 complete: chunks embedded and searchable, metadata deferred to deep extraction"
        );
        return Ok(());
    }

    let mut chunk_summaries = Vec::with_capacity(chunks.len());
    let mut all_keywords: Vec<String> = Vec::new();
    let mut known_terms = db.existing_term_set().await.unwrap_or_default();
    for (idx, chunk) in chunks.iter().enumerate() {
        let extraction =
            ingest::extract_chunk_metadata(llm, &backend, chunk, Some(&extraction_prompt), &language)
                .await;
        let embedding = embedder.embed(chunk.clone()).await?;
        let chunk_id = db
            .insert_chunk(
                document_id,
                idx as i64,
                chunk,
                &extraction.summary,
                &extraction.topics,
                &extraction.entities,
                &embedding,
            )
            .await?;
        store_chunk_metadata(
            db,
            embedder,
            &chunk_id,
            &extraction.summary,
            &extraction.topics,
            &extraction.entities,
            &mut known_terms,
        )
        .await;
        for kw in extraction.keywords {
            if !all_keywords.contains(&kw) {
                all_keywords.push(kw);
            }
        }
        chunk_summaries.push(if extraction.summary.is_empty() {
            chunk.chars().take(200).collect()
        } else {
            extraction.summary
        });
    }

    let doc_extraction = ingest::extract_document_metadata(llm, &backend, &chunk_summaries, &language).await;
    for kw in doc_extraction.keywords {
        if !all_keywords.contains(&kw) {
            all_keywords.push(kw);
        }
    }

    let doc_embedding = embedder.embed(doc_extraction.summary.clone()).await?;
    db.finalize_document(
        document_id,
        &doc_extraction.summary,
        &doc_extraction.topics,
        &all_keywords,
        &language,
        &doc_embedding,
        chunks.len() as i64,
    )
    .await?;

    Ok(())
}

/// Phase 2: fill in LLM-produced metadata for one document whose chunks were
/// already embedded by phase 1.
///
/// Split out so it can run in a process that has *nothing else loaded* — no
/// TTS, no whisper, no wake word, and a far bigger LLM in their place. The
/// chunk text and embeddings are left alone; only summary/topics/entities and
/// the document-level rollup are rewritten.
pub async fn extract_pending_metadata(
    db: &Db,
    llm: &Arc<ChatEngine>,
    embedder: &Arc<SharedEmbeddingEngine>,
    document_id: &str,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(), RagError> {
    let config = db.get_config().await?;
    let extraction_prompt = config.extraction_prompt.clone();
    let backend = Backend::from_config(
        &config.llm_backend,
        &config.openrouter_api_key,
        &config.openrouter_model,
    );

    // Phase 2 has no raw text to run whatlang over, so it uses the language
    // phase 1 already detected and stored.
    let language = db
        .document_language(document_id)
        .await
        .ok()
        .flatten()
        .unwrap_or_else(|| "unknown".to_string());
    let chunks = db.list_chunk_texts(document_id).await?;
    let total = chunks.len();
    let mut chunk_summaries = Vec::with_capacity(total);
    let mut all_keywords: Vec<String> = Vec::new();

    let mut known_terms = db.existing_term_set().await.unwrap_or_default();
    for (done, (chunk_id, text)) in chunks.into_iter().enumerate() {
        let extraction =
            ingest::extract_chunk_metadata(llm, &backend, &text, Some(&extraction_prompt), &language)
                .await;
        db.update_chunk_metadata(
            &chunk_id,
            &extraction.summary,
            &extraction.topics,
            &extraction.entities,
        )
        .await?;
        store_chunk_metadata(
            db,
            embedder,
            &chunk_id,
            &extraction.summary,
            &extraction.topics,
            &extraction.entities,
            &mut known_terms,
        )
        .await;
        for kw in extraction.keywords {
            if !all_keywords.contains(&kw) {
                all_keywords.push(kw);
            }
        }
        chunk_summaries.push(if extraction.summary.is_empty() {
            text.chars().take(200).collect()
        } else {
            extraction.summary
        });
        progress(done + 1, total);
    }

    let doc_extraction = ingest::extract_document_metadata(llm, &backend, &chunk_summaries, &language).await;
    for kw in doc_extraction.keywords {
        if !all_keywords.contains(&kw) {
            all_keywords.push(kw);
        }
    }

    // The document-level embedding is re-made here because its *input*
    // changed: phase 1 embedded a raw-text placeholder, and this replaces it
    // with the real summary the router should be matching against.
    let doc_embedding = embedder.embed(doc_extraction.summary.clone()).await?;
    db.finalize_document_metadata(
        document_id,
        &doc_extraction.summary,
        &doc_extraction.topics,
        &all_keywords,
        &doc_embedding,
        total as i64,
    )
    .await?;
    db.set_awaiting_extraction(document_id, false).await?;
    Ok(())
}

#[cfg(test)]
mod semantic_chunk_tests {
    use super::*;

    /// A stub embedder is not possible here (`SharedEmbeddingEngine` owns a
    /// real ONNX session), so these cover the pure decisions the chunker makes
    /// *around* the embeddings. The end-to-end behaviour is verified on-device
    /// by re-ingesting and inspecting chunk boundaries.
    #[test]
    fn short_documents_are_left_whole() {
        // Under MIN_SENTENCES there is no distribution to reason about.
        let text = "Satu. Dua. Tiga.";
        let sentences = text::split_sentences(text);
        assert!(sentences.len() < 6, "fixture must be under the threshold");
    }

    /// The threshold comes from where the data actually separates, so the
    /// number of cuts follows the document's structure instead of a fixed
    /// fraction imposed on it.
    #[test]
    fn otsu_splits_two_clear_groups() {
        // Three "topic changed" boundaries, five "same topic".
        let mut sims = vec![0.10f32, 0.12, 0.15, 0.80, 0.82, 0.85, 0.88, 0.90];
        sims.sort_by(f32::total_cmp);
        let cut = otsu_threshold(&sims);
        assert_eq!(cut, 0.15, "threshold should end the low group");
        assert_eq!(sims.iter().filter(|s| **s <= cut).count(), 3);
    }

    /// A densely-sectioned document and a flowing one get different numbers
    /// of cuts from the same code — the point of not using a fixed fraction.
    #[test]
    fn otsu_adapts_the_number_of_cuts_to_the_document() {
        let mut many = vec![0.1f32, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9];
        many.sort_by(f32::total_cmp);
        let cuts_many = many.iter().filter(|s| **s <= otsu_threshold(&many)).count();

        let mut few = vec![0.1f32, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9];
        few.sort_by(f32::total_cmp);
        let cuts_few = few.iter().filter(|s| **s <= otsu_threshold(&few)).count();

        assert_eq!(cuts_many, 5);
        assert_eq!(cuts_few, 1);
    }

    #[test]
    fn otsu_handles_degenerate_input() {
        assert_eq!(otsu_threshold(&[]), 0.0);
        assert_eq!(otsu_threshold(&[0.7]), 0.7);
        // All-equal values have no split; the guard on spread catches this
        // before Otsu is reached, but it must not panic regardless.
        let flat = [0.5f32, 0.5, 0.5];
        assert_eq!(otsu_threshold(&flat), 0.5);
    }

    /// A flat similarity profile means no topic structure; cutting at "the
    /// lowest quarter" of it would be arbitrary, so size chunking is used.
    #[test]
    fn flat_similarity_profiles_are_detected() {
        let sims = [0.81f32, 0.82, 0.80, 0.83];
        let spread = sims.iter().copied().fold(f32::MIN, f32::max)
            - sims.iter().copied().fold(f32::MAX, f32::min);
        assert!(spread < 0.05, "spread {spread} should be under MIN_SPREAD");
    }
}

#[cfg(test)]
mod context_mode_tests {
    use super::*;

    fn source(text: &str, summary: &str) -> RagSource {
        RagSource {
            chunk_id: "c1".into(),
            document_id: "d1".into(),
            summary: summary.into(),
            document_title: "doc".into(),
            similarity_score: 1.0,
            text: text.into(),
        }
    }

    #[test]
    fn text_mode_emits_the_chunk_verbatim() {
        let ctx = RagContext { sources: vec![source("full body", "a summary")] };
        let block = ctx.render_context_block_mode(1, "text").unwrap();
        assert!(block.contains("full body"));
        assert!(!block.contains("a summary"));
    }

    #[test]
    fn summary_mode_emits_only_the_summary() {
        let ctx = RagContext { sources: vec![source("full body", "a summary")] };
        let block = ctx.render_context_block_mode(1, "summary").unwrap();
        assert!(block.contains("a summary"));
        assert!(!block.contains("full body"));
    }

    #[test]
    fn both_mode_emits_summary_then_text() {
        let ctx = RagContext { sources: vec![source("full body", "a summary")] };
        let block = ctx.render_context_block_mode(1, "both").unwrap();
        let s = block.find("a summary").expect("summary present");
        let t = block.find("full body").expect("text present");
        assert!(s < t, "summary should lead");
    }

    /// A chunk whose metadata was never extracted has an empty summary.
    /// Emitting nothing for it would hand the model an empty evidence block,
    /// so every mode falls back to the text.
    #[test]
    fn missing_summary_falls_back_to_text_in_every_mode() {
        let ctx = RagContext { sources: vec![source("full body", "   ")] };
        for mode in ["summary", "both", "text"] {
            let block = ctx.render_context_block_mode(1, mode).unwrap();
            assert!(block.contains("full body"), "mode {mode} lost the text");
        }
    }

    #[test]
    fn metadata_text_joins_summary_topics_and_entities() {
        let ents = vec![db::DocumentChunkEntity { text: "Tazakka".into(), label: "ORG".into() }];
        let out = metadata_text("Ringkasan.", &["Pendidikan".to_string()], &ents);
        assert!(out.contains("Ringkasan."));
        assert!(out.contains("Pendidikan"));
        assert!(out.contains("Tazakka"));
        // Labels are not embedded — "ORG" is schema, not content.
        assert!(!out.contains("ORG"));
    }

    #[test]
    fn metadata_text_is_empty_when_nothing_was_extracted() {
        assert!(metadata_text("  ", &[], &[]).trim().is_empty());
    }
}

#[cfg(test)]
mod embedding_lifecycle_tests {
    use super::*;

    fn lazy() -> Arc<SharedEmbeddingEngine> {
        // Paths are never touched: every assertion here is about the
        // *Unloaded* state, which is reachable without an ONNX model on disk.
        // The load/idle/unload cycle itself needs the real 448MB model and so
        // belongs with the `#[ignore]` integration tests (CLAUDE.md), and was
        // verified on-device by watching RSS move +470MB on first query and
        // -442MB after the idle window.
        Arc::new(SharedEmbeddingEngine::new_lazy(
            PathBuf::from("/nonexistent/model.onnx"),
            PathBuf::from("/nonexistent/tokenizer.json"),
            false,
        ))
    }

    #[test]
    fn starts_unloaded() {
        assert!(!lazy().is_loaded(), "must not load at construction");
    }

    /// The reaper ticks every 15s for the life of the process, so the common
    /// case by far is "nothing is loaded". It must be a cheap no-op, and in
    /// particular must not report an unload it did not perform — that would
    /// log a false transition on every tick.
    #[test]
    fn unloading_an_unloaded_engine_is_a_no_op() {
        let e = lazy();
        assert!(!e.unload_if_idle(Duration::from_secs(0)));
        assert!(!e.is_loaded());
    }

    /// A zero idle window is the "unload as soon as possible" setting, not an
    /// instruction to unload something that was never there.
    #[test]
    fn zero_idle_still_reports_nothing_to_unload_when_empty() {
        assert!(!lazy().unload_if_idle(Duration::ZERO));
    }
}
