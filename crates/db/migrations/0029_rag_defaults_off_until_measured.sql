-- Ship the metadata filter and the metadata blend OFF.
--
-- 0027 introduced them enabled (`rag_term_match_top_n = 8`,
-- `rag_metadata_weight = 0.4`). Measured on the corpus present at the time —
-- 8 chunks, 6 questions labelled by reading the chunk that actually contains
-- the answer — that was a regression:
--
--     variant             precision@3   mean rank of correct chunk
--     baseline (text)        100.0%        1.00
--     filter only             50.0%        1.00
--     hybrid only            100.0%        1.25
--     filter + hybrid         50.0%        1.50
--
-- The filter excluded the correct chunk on two of four answerable questions.
-- The cause is term *coverage*, not the ranking: the chunk holding the santri
-- count carries no topic or entity that "Berapa jumlah santri di Tazakka?"
-- matches, so nominating by term drops it before the vector search ever sees
-- it. `rag_min_candidates` does not save this — the candidate set was large
-- enough to be trusted, just wrong.
--
-- So both default to off, and `rag-retrieval-eval` is the tool for deciding
-- whether to turn them on for a given corpus. That sample is far too small to
-- conclude the idea is bad; it is big enough to conclude it must not be the
-- default.
--
-- Guarded on 0027's exact values so a deliberate choice is never overwritten.
UPDATE app_config SET value = '0'
WHERE key = 'rag_term_match_top_n' AND value = '8';

UPDATE app_config SET value = '0.0'
WHERE key = 'rag_metadata_weight' AND value = '0.4';
