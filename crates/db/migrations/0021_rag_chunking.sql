-- Retrieval tuning for time-to-first-audio.
--
-- Chunks were 500 words (~3561 chars measured) and `rag_chunk_top_k` was 4, so
-- every knowledge turn prefilled ~14,000 characters of retrieved text into a
-- 2048-token window — much of it then trimmed away unused. Prefill scales
-- linearly with tokens, and prefill is the gap between the user finishing
-- their question and the robot starting to speak.
--
-- Smaller chunks are also *more precise*: one embedding over 500 words is a
-- mean of mostly-irrelevant text. 160 words with 20% overlap (10% is too
-- little at this size — a fact spans a boundary far more often) plus top_k=3
-- gives ~3300 chars, a >4x cut, with better-targeted evidence.
--
-- Takes effect on re-ingestion; existing chunks keep their old boundaries.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('rag_chunk_words', '160'),
    ('rag_chunk_overlap_words', '32');
UPDATE app_config SET value = '3' WHERE key = 'rag_chunk_top_k' AND value = '4';
