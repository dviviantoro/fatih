-- Groq as a third LLM backend alongside `local` and `openrouter`.
--
-- Its own key and model, not shared with OpenRouter's: both can be configured
-- at once so switching between them in /config doesn't mean re-pasting a
-- credential. `llm_backend` now accepts 'local' | 'openrouter' | 'groq'.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('groq_api_key', ''),
    ('groq_model', '');
