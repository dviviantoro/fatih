-- Optional cloud text-to-speech (OpenRouter's OpenAI-compatible
-- /audio/speech endpoint).
--
-- Same posture as llm_backend/stt_backend: 'local' by default (Supertonic on
-- this device), 'openrouter' is an explicit opt-in that sends the text of
-- every spoken reply off the device. Falls back to local when not fully
-- configured, and a failed cloud request falls back to the local voice for
-- that chunk rather than leaving the robot silent.
--
-- `openrouter_tts_voice` is the provider-side voice name (alloy, nova, ...),
-- distinct from `tts_voice` which selects a local Supertonic style.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('tts_backend', 'local'),
    ('openrouter_tts_model', ''),
    ('openrouter_tts_voice', 'alloy');
