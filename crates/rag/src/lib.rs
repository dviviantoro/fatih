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
    let chunks = db
        .list_all_chunks_with_embeddings()
        .await?
        .into_iter()
        .map(|c| ChunkRecord {
            id: c.id,
            document_id: c.document_id,
            text: c.text,
            embedding: c.embedding,
        })
        .collect();
    Ok(RetrievalIndex::new(documents, chunks))
}

/// One retrieved chunk actually injected into the prompt, plus its
/// similarity score and text — for persisting `message_sources`, for the
/// UI's "sources" display (ui_architecture.md §2.2), and for rendering the
/// prompt context block (see [`RagContext::render_context_block`]).
#[derive(Debug, Clone)]
pub struct RagSource {
    pub chunk_id: String,
    pub document_id: String,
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
    pub fn render_context_block(&self, max_chunks: usize) -> Option<String> {
        if max_chunks == 0 || self.sources.is_empty() {
            return None;
        }
        let mut block = String::from(RAG_CONTEXT_HEADER);
        // Header and separators count against the budget too — they were
        // previously free, quietly putting the block over.
        let mut remaining = CONTEXT_CHAR_BUDGET.saturating_sub(RAG_CONTEXT_HEADER.chars().count());
        let mut included = 0usize;
        for source in self.sources.iter().take(max_chunks) {
            let cost = source.text.chars().count() + SEPARATOR.chars().count();
            // Drop a whole chunk rather than truncating it. A chunk cut
            // mid-sentence ends mid-fact, and the model will confidently
            // complete it — worse than the chunk simply being absent.
            if cost > remaining {
                break;
            }
            block.push_str(SEPARATOR);
            block.push_str(&source.text);
            block.push('\n');
            remaining -= cost;
            included += 1;
        }
        if included == 0 {
            // Every candidate was individually over budget: keep the most
            // relevant one, truncated, rather than returning no evidence.
            let first = &self.sources[0];
            block.push_str(SEPARATOR);
            block.push_str(truncate_on_word_boundary(&first.text, remaining));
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
    if index.document_count() == 0 {
        return RagContext::default();
    }

    let matched_docs = index.route(query_embedding, threshold);
    if matched_docs.is_empty() {
        return RagContext::default();
    }

    let retrieved = index.retrieve(&matched_docs, query_embedding, top_k);
    if retrieved.is_empty() {
        return RagContext::default();
    }

    let sources = retrieved
        .into_iter()
        .map(|(chunk, score)| RagSource {
            chunk_id: chunk.id.clone(),
            document_id: chunk.document_id.clone(),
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
    let chunks = text::chunk_text(
        &raw_text,
        chunk_cfg.rag_chunk_words.max(1) as usize,
        chunk_cfg.rag_chunk_overlap_words.max(0) as usize,
    );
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
    for (idx, chunk) in chunks.iter().enumerate() {
        let extraction =
            ingest::extract_chunk_metadata(llm, &backend, chunk, Some(&extraction_prompt)).await;
        let embedding = embedder.embed(chunk.clone()).await?;
        db.insert_chunk(
            document_id,
            idx as i64,
            chunk,
            &extraction.summary,
            &extraction.topics,
            &extraction.entities,
            &embedding,
        )
        .await?;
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

    let doc_extraction = ingest::extract_document_metadata(llm, &backend, &chunk_summaries).await;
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

    let chunks = db.list_chunk_texts(document_id).await?;
    let total = chunks.len();
    let mut chunk_summaries = Vec::with_capacity(total);
    let mut all_keywords: Vec<String> = Vec::new();

    for (done, (chunk_id, text)) in chunks.into_iter().enumerate() {
        let extraction =
            ingest::extract_chunk_metadata(llm, &backend, &text, Some(&extraction_prompt)).await;
        db.update_chunk_metadata(
            &chunk_id,
            &extraction.summary,
            &extraction.topics,
            &extraction.entities,
        )
        .await?;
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

    let doc_extraction = ingest::extract_document_metadata(llm, &backend, &chunk_summaries).await;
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
