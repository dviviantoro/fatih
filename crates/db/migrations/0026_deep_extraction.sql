-- Two-phase ingestion, so knowledge extraction can use a model far larger
-- than the one that fits alongside the conversational stack.
--
-- Summaries, topics and named entities are produced by the *LLM*, not the
-- embedding model — the embedder only turns text into vectors for similarity
-- search. Extraction quality is therefore capped by whatever chat model fits
-- next to TTS, whisper and the wake word, which on this 7.4GB board is
-- currently a 1.5B. Measured: with those unloaded there is room for ~5GB of
-- weights, enough for the 7B sitting unused in models/llm.
--
-- So ingestion splits:
--   phase 1 (normal running) — extract text, chunk, embed, store. Fast, and
--            the document is immediately searchable, just without summaries.
--   phase 2 (`--extract-only`) — the server re-execs into a mode that loads
--            *only* the big model and the embedder, fills in the metadata,
--            and re-execs back. Memory is reclaimed by the kernel across
--            exec, which is why this needs no unload machinery.
--
-- `awaiting_extraction` marks documents through phase 1 but not phase 2. A
-- separate column rather than a new `status` value because status drives the
-- knowledge page's badges and the router's "ready" filter — a doc with
-- embeddings but no summaries is genuinely usable for retrieval and should
-- keep counting as ready.
ALTER TABLE documents ADD COLUMN awaiting_extraction INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_documents_awaiting_extraction
    ON documents(awaiting_extraction) WHERE awaiting_extraction = 1;

-- Which model phase 2 loads. Empty = fall back to the normal chat model,
-- which makes deep extraction a no-op improvement rather than an error.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('extraction_llm_model_path', ''),
    ('deep_extraction_enabled', '0');
