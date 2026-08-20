-- Lets `/config` pick the whisper.cpp ASR model (models/asr/*.bin) the same
-- way it already picks the LLM and embedding models, so trying `small` vs
-- `large-v3-turbo-q5_0` vs `large-v3-turbo` doesn't mean hand-editing
-- config.toml. Empty (the default) means "use config.toml's [models]
-- whisper_model_path", so existing installs keep their current model.
--
-- Like `llm_model_path`/`embedding_model_path`, this is NOT hot-reloadable
-- (CLAUDE.md): the whisper-server subprocess is spawned once at startup with
-- its model baked in, so a change here takes effect on the next restart.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('asr_model_path', '');
