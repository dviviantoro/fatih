-- SHA256 hash of the original filename (hex), the on-disk location of the
-- saved upload (relative to data/uploads/), detected document language, and
-- a keyword list distinct from `topics` (specific terms vs. high-level
-- themes) — backs the "extracted metadata" JSON view (GET
-- /api/documents/{id}/extracted). Existing rows get NULL for all four
-- (they predate ingestion tracking this data).
ALTER TABLE documents ADD COLUMN content_hash TEXT;
ALTER TABLE documents ADD COLUMN storage_path TEXT;
ALTER TABLE documents ADD COLUMN language TEXT;
ALTER TABLE documents ADD COLUMN keywords TEXT;
