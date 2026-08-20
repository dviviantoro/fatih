-- The spoken-fallback wake phrase (crate `orchestrator::wake_phrase`'s fuzzy
-- ASR-transcript matcher target). Independent of the primary openWakeWord
-- ONNX model, which stays pinned to whatever phrase it was actually trained
-- on ("fatih" for this deployment's wakeword_v1.onnx) until it is retrained
-- offline — see CLAUDE.md. Defaults to "fatih" so existing installs keep
-- their current behavior unchanged.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('wake_phrase', 'fatih');
