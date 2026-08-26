-- Metadata-enriched retrieval: filter by the corpus's own vocabulary before
-- doing vector search, and let chunk metadata influence the vector score.
--
-- Retrieval today embeds raw chunk text and nothing else. The LLM already
-- writes a summary, topics and named entities per chunk, and none of it
-- reaches retrieval — it is display-only. This adds two things:
--
--   `rag_terms`                          — one row per distinct topic/entity
--                                          string in the corpus, with its
--                                          embedding
--   `document_chunks.metadata_embedding` — a second vector per chunk, over
--                                          summary+topics+entities
--
-- **Why the term embeddings are persisted rather than computed at startup.**
-- Building them on boot would require the embedding model, and that model is
-- deliberately lazy-loaded and idle-unloaded (see `SharedEmbeddingEngine`) so
-- that plain conversation never pays its ~450MB. Terms are embedded once at
-- ingest, where the embedder is already resident, and read back as plain
-- blobs at startup — so this changes nothing about the lazy behaviour.
--
-- The `term -> chunk` posting list and per-term document frequency are NOT
-- stored: they are rebuilt in memory at `load_index` from the chunk rows
-- already being read, which needs no model and keeps a single source of
-- truth for which chunk holds which term.
CREATE TABLE IF NOT EXISTS rag_terms (
    term       TEXT PRIMARY KEY,
    embedding  BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

-- Nullable on purpose: a chunk whose metadata has not been extracted yet
-- scores on its text vector alone, so a partially-extracted corpus degrades
-- instead of breaking.
ALTER TABLE document_chunks ADD COLUMN metadata_embedding BLOB;

INSERT OR IGNORE INTO app_config (key, value) VALUES
    -- Blend between the text vector and the metadata vector.
    -- 0.0 reproduces today's behaviour exactly, which is what makes an
    -- honest A/B possible; 1.0 is metadata-only.
    ('rag_metadata_weight', '0.4'),
    -- What is pasted into the prompt per retrieved chunk:
    -- 'text' (~1092 chars, today), 'summary' (~256), or 'both'.
    -- Stays 'text' until the trade has actually been measured — a summary is
    -- ~4.3x less prefill but the model can no longer quote specifics.
    ('rag_context_mode', 'text'),
    -- Below this many term-matched chunks the filter is ignored and the
    -- search falls back to every chunk, so an unusually phrased question can
    -- never retrieve *less* than it does today.
    ('rag_min_candidates', '3'),
    -- Cosine floor for treating a stored term as one the question is about.
    ('rag_term_match_threshold', '0.45'),
    -- Hard cap on matched terms, so a query near the centroid of the whole
    -- vocabulary cannot select everything.
    ('rag_term_match_top_n', '8');
