-- Per-stage compute device for the *offline* engines.
--
-- 'gpu' (the default) runs the stage on this board's Ampere GPU; 'cpu' keeps
-- it on the six Cortex-A78AE cores. All three are **restart-only** — the
-- device is chosen when the model loads, and model loading is explicitly not
-- hot-reloadable (CLAUDE.md).
--
-- Why anyone would pick CPU on a board with a GPU: the GPU shares one 7.4GB
-- pool with the CPU, so moving a stage off it frees GPU-side working set for
-- the others, and it isolates whether a stage is genuinely CUDA-accelerated
-- (see RESOURCE.md's finding that ONNX ops were partly falling back to CPU).
-- Only the offline engines have a device at all; the cloud backends run on
-- somebody else's hardware.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('llm_device', 'gpu'),
    ('stt_device', 'gpu'),
    ('tts_device', 'gpu');
