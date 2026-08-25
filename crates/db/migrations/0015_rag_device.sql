-- Compute device for the RAG embedding model, same pattern as
-- 0009_compute_device.sql for llm/stt/tts. Defaults to GPU, same as the
-- others; falls back to CPU on its own if CUDA is unavailable.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('rag_device', 'gpu');
