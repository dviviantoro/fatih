-- Optional cloud speech-to-text (OpenRouter's OpenAI-compatible
-- /audio/transcriptions endpoint).
--
-- Same shape and same posture as `llm_backend`: 'local' by default (the
-- bundled whisper-server), 'openrouter' is an explicit opt-in that uploads
-- **recorded audio** off the device. Selecting it without both a key and a
-- model resolves back to local at runtime (`asr::Backend::from_config`), and
-- a cloud request that fails is retried locally rather than losing the
-- utterance.
--
-- Reuses `openrouter_api_key` from migration 0006 — one account, one key,
-- shared by every stage that can talk to OpenRouter.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('stt_backend', 'local'),
    ('openrouter_stt_model', '');
