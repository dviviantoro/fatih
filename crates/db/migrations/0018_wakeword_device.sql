-- Compute device for the wake-word detector, defaulting to CPU (unlike the
-- other stages, which default to GPU).
--
-- Its three ONNX models total ~2.7MB, so the GPU buys nothing measurable, but
-- requesting the CUDA execution provider makes ORT lazily create cuBLAS and
-- cuDNN handles whose reservations dwarf the models. With llama.cpp and
-- Supertonic already resident that failed with
-- `CUDNN failure 4000: CUDNN_STATUS_INTERNAL_ERROR` from cudnnCreate, and
-- took the whole hands-free loop down with it — the robot stopped answering
-- its wake word entirely. CPU is both faster here and strictly more robust.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('wakeword_device', 'cpu');
