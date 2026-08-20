-- Optional cloud LLM backend (OpenRouter).
--
-- The platform is offline-first by design and stays that way by default:
-- `llm_backend` defaults to 'local', which is the llama.cpp engine loaded
-- from `[models] llm_gguf_path`. Setting it to 'openrouter' is an explicit,
-- per-deployment opt-in that sends prompts, conversation history, and any
-- retrieved document excerpts off the device.
--
-- Selecting 'openrouter' without both a key and a model resolves back to
-- 'local' at runtime (see `llm::Backend::from_config`) rather than failing
-- every turn — a half-configured cloud backend should leave a working robot.
--
-- `openrouter_api_key` is a secret: `GET /api/config` never returns it (the
-- field is `skip_serializing`; the API exposes only a boolean
-- `openrouter_api_key_set` and the last four characters as a hint).
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('llm_backend', 'local'),
    ('openrouter_api_key', ''),
    ('openrouter_model', '');
