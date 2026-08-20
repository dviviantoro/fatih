mod embedding;
mod index;
mod ingest;
mod text;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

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
    },
    Loaded(EmbeddingEngine),
}

impl EmbeddingState {
    /// Loads the model on first call (a knowledge-base query or document
    /// upload); every call after that reuses the already-loaded session.
    fn get_or_load(&mut self) -> Result<&mut EmbeddingEngine, RagError> {
        if let EmbeddingState::Unloaded { model_path, tokenizer_path } = self {
            tracing::info!(path = %model_path.display(), "loading RAG embedding model (first use)");
            let engine = EmbeddingEngine::load(model_path, tokenizer_path)?;
            tracing::info!("RAG embedding model loaded");
            *self = EmbeddingState::Loaded(engine);
        }
        let EmbeddingState::Loaded(engine) = self else {
            // Only reachable if the `if let` above didn't run because we were
            // already `Loaded` — i.e. never, but a typed error costs nothing
            // and keeps this crate panic-free per CLAUDE.md.
            return Err(RagError::Inference(
                "embedding engine failed to initialize".to_string(),
            ));
        };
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
    pub fn new_lazy(model_path: PathBuf, tokenizer_path: PathBuf) -> Self {
        Self {
            inner: Mutex::new(EmbeddingState::Unloaded { model_path, tokenizer_path }),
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
        for source in self.sources.iter().take(max_chunks) {
            block.push_str("---\n");
            block.push_str(&source.text);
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
    if index.document_count() == 0 || query.trim().is_empty() {
        return RagContext::default();
    }

    let query_embedding = match embedder.embed(query.to_string()).await {
        Ok(e) => e,
        Err(e) => {
            tracing::warn!(error = %e, "rag query embedding failed; skipping RAG for this turn");
            return RagContext::default();
        }
    };

    let matched_docs = index.route(&query_embedding, threshold);
    if matched_docs.is_empty() {
        return RagContext::default();
    }

    let retrieved = index.retrieve(&matched_docs, &query_embedding, top_k);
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
    let chunks = text::chunk_text(&raw_text, 500, 50);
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
