-- Per-engine generation/synthesis knobs that were previously compile-time
-- constants, so `/config`'s LLM and TTS tabs can actually tune them instead
-- of only describing what they are fixed at.
--
-- Defaults here are exactly the constants they replace, so an existing
-- install behaves identically until someone deliberately changes one:
--   llm_temperature / llm_top_p / llm_max_tokens  <- GenerationConfig::default()
--   llm_voice_max_tokens                          <- orchestrator VOICE_MAX_TOKENS
--   llm_n_ctx                                     <- robot-server's NonZeroU32::new(4096)
--   tts_steps / tts_first_chunk_steps / tts_speed <- orchestrator TTS_* constants
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('llm_temperature', '0.7'),
    ('llm_top_p', '0.9'),
    ('llm_max_tokens', '512'),
    ('llm_voice_max_tokens', '120'),
    ('llm_n_ctx', '4096'),
    ('tts_steps', '8'),
    ('tts_first_chunk_steps', '4'),
    ('tts_speed', '1.15');
