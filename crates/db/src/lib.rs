mod error;
mod types;

use std::sync::{Arc, Mutex};

use rusqlite::Connection;
use rusqlite::OptionalExtension;
use rusqlite_migration::{Migrations, M};

pub use error::DbError;
pub use types::*;

#[derive(Clone)]
pub struct Db {
    conn: Arc<Mutex<Connection>>,
}

fn migrations() -> Migrations<'static> {
    Migrations::new(vec![
        M::up(include_str!("../migrations/0001_init.sql")),
        M::up(include_str!("../migrations/0002_extracted_metadata.sql")),
        M::up(include_str!("../migrations/0003_wake_phrase.sql")),
        M::up(include_str!("../migrations/0004_asr_model_path.sql")),
        M::up(include_str!("../migrations/0005_conversation_memory.sql")),
        M::up(include_str!("../migrations/0006_openrouter.sql")),
        M::up(include_str!("../migrations/0007_stt_backend.sql")),
        M::up(include_str!("../migrations/0008_tts_backend.sql")),
        M::up(include_str!("../migrations/0009_compute_device.sql")),
        M::up(include_str!("../migrations/0010_robot_mode.sql")),
        M::up(include_str!("../migrations/0011_mcu.sql")),
        M::up(include_str!("../migrations/0012_vad_timing.sql")),
        M::up(include_str!("../migrations/0013_mic_gain.sql")),
        M::up(include_str!("../migrations/0014_mic_gain_default_reset.sql")),
        M::up(include_str!("../migrations/0015_rag_device.sql")),
        M::up(include_str!("../migrations/0016_engine_tuning.sql")),
        M::up(include_str!("../migrations/0017_llm_n_ctx_2048.sql")),
        M::up(include_str!("../migrations/0018_wakeword_device.sql")),
        M::up(include_str!("../migrations/0019_strip_nul_from_chunks.sql")),
        M::up(include_str!("../migrations/0020_groq.sql")),
        M::up(include_str!("../migrations/0021_rag_chunking.sql")),
        M::up(include_str!("../migrations/0022_backchannel.sql")),
        M::up(include_str!(
            "../migrations/0023_filler_variants_and_asr_temperature.sql"
        )),
        M::up(include_str!(
            "../migrations/0024_filler_rewording_and_memory_budget.sql"
        )),
        M::up(include_str!(
            "../migrations/0025_memory_ceiling_semantics.sql"
        )),
        M::up(include_str!("../migrations/0026_deep_extraction.sql")),
        M::up(include_str!("../migrations/0027_metadata_rag.sql")),
        M::up(include_str!(
            "../migrations/0028_unfreeze_extraction_prompt.sql"
        )),
        M::up(include_str!(
            "../migrations/0029_rag_defaults_off_until_measured.sql"
        )),
        M::up(include_str!(
            "../migrations/0030_route_threshold_for_chunk_evidence.sql"
        )),
        M::up(include_str!("../migrations/0031_route_threshold_035.sql")),
    ])
}

async fn with_conn<T, F>(conn: Arc<Mutex<Connection>>, f: F) -> Result<T, DbError>
where
    F: FnOnce(&Connection) -> Result<T, DbError> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(move || {
        let conn = conn
            .lock()
            .map_err(|_| DbError::Internal("db mutex poisoned".to_string()))?;
        f(&conn)
    })
    .await
    .map_err(|e| DbError::Internal(e.to_string()))?
}

fn parse_document_status(s: &str, col: usize) -> rusqlite::Result<DocumentStatus> {
    match s {
        "pending" => Ok(DocumentStatus::Pending),
        "processing" => Ok(DocumentStatus::Processing),
        "ready" => Ok(DocumentStatus::Ready),
        "failed" => Ok(DocumentStatus::Failed),
        _ => Err(rusqlite::Error::InvalidColumnType(
            col,
            "status".into(),
            rusqlite::types::Type::Text,
        )),
    }
}

fn parse_message_role(s: &str, col: usize) -> rusqlite::Result<MessageRole> {
    match s {
        "user" => Ok(MessageRole::User),
        "assistant" => Ok(MessageRole::Assistant),
        "system" => Ok(MessageRole::System),
        _ => Err(rusqlite::Error::InvalidColumnType(
            col,
            "role".into(),
            rusqlite::types::Type::Text,
        )),
    }
}

/// Last four characters of a secret, for a "which key is this?" hint that
/// reveals nothing useful. Short or empty secrets produce no hint at all
/// rather than leaking a meaningful fraction of themselves.
fn key_hint(secret: &str) -> String {
    let secret = secret.trim();
    if secret.chars().count() < 8 {
        return String::new();
    }
    let tail: String = secret
        .chars()
        .skip(secret.chars().count().saturating_sub(4))
        .collect();
    format!("…{tail}")
}

/// Normalizes a stored compute-device value, defaulting to `"gpu"`.
///
/// Anything unrecognized becomes `"gpu"` rather than being passed through: a
/// typo here would otherwise silently decide where a model runs, and the GPU
/// path already falls back to CPU on its own if CUDA is unavailable.
fn device_or_gpu(raw: Option<String>) -> String {
    match raw.as_deref().map(str::trim) {
        Some("cpu") => "cpu".to_string(),
        _ => "gpu".to_string(),
    }
}

/// Parses a stored numeric setting, falling back to `default` when it is
/// missing or unparseable, then clamping into `[min, max]`.
///
/// Clamping rather than erroring because these are engine knobs read on the
/// hot path: a `tts_steps` of 0 or an `llm_n_ctx` of 0 would break synthesis
/// or model loading outright, and a config row is not worth taking the robot
/// down over. The `/config` UI constrains the same ranges up front, so this
/// only catches hand-edited or migrated-in values.
fn clamped<T>(raw: Option<String>, default: T, min: T, max: T) -> T
where
    T: std::str::FromStr + PartialOrd,
{
    let v = raw.and_then(|v| v.trim().parse::<T>().ok()).unwrap_or(default);
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

fn set_config_value(conn: &Connection, key: &str, value: &str) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO app_config (key, value, updated_at)
         VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ','now'))
         ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

impl Db {
    pub fn open(path: &str) -> Result<Self, DbError> {
        let mut conn = Connection::open(path)?;
        conn.pragma_update(None, "foreign_keys", true)?;
        // Write-ahead logging with relaxed sync. Every message the robot
        // stores sits on the conversational critical path — under the default
        // rollback journal + FULL sync, each `create_message` is a blocking
        // fsync between "prompt is ready" and "the LLM starts", on the same
        // process-wide connection mutex everything else queues behind.
        //
        // NORMAL still fsyncs at checkpoints; the exposure is that a power
        // cut can lose the most recent transactions. For a conversation log
        // on a robot that is the right trade — losing the last utterance to a
        // hard power loss costs nothing, and the database cannot corrupt.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        migrations().to_latest(&mut conn)?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.strip_stored_nuls()?;
        Ok(db)
    }

    /// Removes NUL bytes from already-stored document text.
    ///
    /// `pdf_extract` emits U+0000 for glyphs it cannot map, and llama.cpp's
    /// chat template is a `CString` — so a chunk containing one broke both its
    /// own metadata extraction (empty summary/topics) and every later chat
    /// that retrieved it. `rag::text::sanitize_extracted` stops new ones at
    /// ingestion; this repairs what was ingested before that.
    ///
    /// **Deliberately in Rust rather than a migration.** NUL cannot be written
    /// as a SQLite string literal — `char(0)` is the empty string — so the SQL
    /// version of this silently did nothing. Runs on every open, but only
    /// writes when there is something to fix, so the steady-state cost is one
    /// scan of a small table.
    fn strip_stored_nuls(&self) -> Result<(), DbError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DbError::Internal("db mutex poisoned".to_string()))?;
        let mut fixed = 0usize;
        for (table, column) in [("document_chunks", "text"), ("documents", "summary")] {
            let rows: Vec<(String, String)> = conn
                .prepare(&format!("SELECT id, {column} FROM {table}"))?
                .query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default()))
                })?
                .collect::<Result<_, _>>()?;
            for (id, value) in rows {
                if !value.contains('\0') {
                    continue;
                }
                conn.execute(
                    &format!("UPDATE {table} SET {column} = ?1 WHERE id = ?2"),
                    rusqlite::params![value.replace('\0', ""), id],
                )?;
                fixed += 1;
            }
        }
        if fixed > 0 {
            tracing::info!(rows = fixed, "stripped NUL bytes from stored document text");
        }
        Ok(())
    }

    pub async fn get_config(&self) -> Result<AppConfig, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt = conn.prepare("SELECT key, value FROM app_config")?;
            let mut map = std::collections::HashMap::new();
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            for row in rows {
                let (k, v) = row?;
                map.insert(k, v);
            }
            // Pulled out before the struct literal so the derived
            // `*_set`/`*_hint` fields can be computed from it without
            // borrowing a partially-built value.
            let openrouter_api_key = map.remove("openrouter_api_key").unwrap_or_default();
            let groq_api_key = map.remove("groq_api_key").unwrap_or_default();
            Ok(AppConfig {
                system_prompt: map.remove("system_prompt").unwrap_or_default(),
                tts_voice: map.remove("tts_voice").unwrap_or_default(),
                idle_timeout_seconds: map
                    .remove("idle_timeout_seconds")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(9),
                wake_threshold: map
                    .remove("wake_threshold")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.6),
                rag_document_similarity_threshold: map
                    .remove("rag_document_similarity_threshold")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.3),
                rag_chunk_words: clamped(map.remove("rag_chunk_words"), 160, 40, 1000),
                rag_chunk_overlap_words: clamped(map.remove("rag_chunk_overlap_words"), 32, 0, 200),
                rag_chunk_top_k: map
                    .remove("rag_chunk_top_k")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(4),
                speaker_volume: map
                    .remove("speaker_volume")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1.0),
                mic_gain: map
                    .remove("mic_gain")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1.0),
                llm_model_path: map.remove("llm_model_path").unwrap_or_default(),
                embedding_model_path: map.remove("embedding_model_path").unwrap_or_default(),
                asr_model_path: map.remove("asr_model_path").unwrap_or_default(),
                llm_backend: map
                    .remove("llm_backend")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "local".to_string()),
                openrouter_model: map.remove("openrouter_model").unwrap_or_default(),
                stt_backend: map
                    .remove("stt_backend")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "local".to_string()),
                openrouter_stt_model: map.remove("openrouter_stt_model").unwrap_or_default(),
                tts_backend: map
                    .remove("tts_backend")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "local".to_string()),
                openrouter_tts_model: map.remove("openrouter_tts_model").unwrap_or_default(),
                mcu_mode: match map.remove("mcu_mode").as_deref().map(str::trim) {
                    Some("serial") => "serial".to_string(),
                    Some("simulated") => "simulated".to_string(),
                    _ => "off".to_string(),
                },
                mcu_port: map.remove("mcu_port").unwrap_or_default(),
                mcu_baud: map
                    .remove("mcu_baud")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(115_200),
                mcu_motion_from_llm: map
                    .remove("mcu_motion_from_llm")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false),
                robot_mode: match map.remove("robot_mode").as_deref().map(str::trim) {
                    Some("natural") => "natural".to_string(),
                    _ => "wake_word".to_string(),
                },
                barge_in_enabled: map
                    .remove("barge_in_enabled")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(true),
                llm_device: device_or_gpu(map.remove("llm_device")),
                stt_device: device_or_gpu(map.remove("stt_device")),
                tts_device: device_or_gpu(map.remove("tts_device")),
                rag_device: device_or_gpu(map.remove("rag_device")),
                // Defaults to CPU, unlike every other stage — see the field docs.
                wakeword_device: match map.remove("wakeword_device").as_deref().map(str::trim) {
                    Some("gpu") => "gpu".to_string(),
                    _ => "cpu".to_string(),
                },
                llm_temperature: clamped(map.remove("llm_temperature"), 0.7, 0.0, 2.0),
                llm_top_p: clamped(map.remove("llm_top_p"), 0.9, 0.0, 1.0),
                // Capped at 1.0, not 2.0 like the LLM: whisper's own fallback
                // ladder never climbs above 1.0, so anything higher is outside
                // the range the decoder was designed for.
                asr_temperature: clamped(map.remove("asr_temperature"), 0.0, 0.0, 1.0),
                // 0 disables idle eviction (keep-forever, the pre-0024
                // behaviour); the upper bound is an hour, past which "unloads
                // when idle" stops being meaningfully different from never.
                rag_idle_unload_seconds: clamped(
                    map.remove("rag_idle_unload_seconds"), 180.0, 0.0, 3600.0,
                ) as i64,
                // Floor of 50%: below that the tab would call almost every
                // real configuration over budget and stop being usable.
                rag_metadata_weight: clamped(map.remove("rag_metadata_weight"), 0.0, 0.0, 1.0),
                rag_context_mode: match map.remove("rag_context_mode").as_deref() {
                    Some("summary") => "summary".to_string(),
                    Some("both") => "both".to_string(),
                    // Anything unrecognized falls back to the pre-0027
                    // behaviour rather than a mode nothing implements.
                    _ => "text".to_string(),
                },
                rag_min_candidates: clamped(map.remove("rag_min_candidates"), 3, 1, 1000),
                rag_term_match_threshold: clamped(
                    map.remove("rag_term_match_threshold"), 0.45, 0.0, 1.0,
                ),
                rag_term_match_top_n: clamped(map.remove("rag_term_match_top_n"), 0, 0, 128),
                extraction_llm_model_path: map
                    .remove("extraction_llm_model_path")
                    .unwrap_or_default(),
                deep_extraction_enabled: map
                    .remove("deep_extraction_enabled")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false),
                last_extraction_report: map
                    .remove("last_extraction_report")
                    .unwrap_or_default(),
                memory_budget_percent: clamped(
                    map.remove("memory_budget_percent"), 100.0, 50.0, 100.0,
                ) as i64,
                llm_max_tokens: clamped(map.remove("llm_max_tokens"), 512, 16, 4096),
                llm_voice_max_tokens: clamped(map.remove("llm_voice_max_tokens"), 120, 16, 2048),
                llm_n_ctx: clamped(map.remove("llm_n_ctx"), 2048, 512, 32768),
                tts_steps: clamped(map.remove("tts_steps"), 8, 1, 32),
                tts_first_chunk_steps: clamped(map.remove("tts_first_chunk_steps"), 4, 1, 32),
                tts_speed: clamped(map.remove("tts_speed"), 1.15, 0.5, 2.0),
                openrouter_tts_voice: map
                    .remove("openrouter_tts_voice")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "alloy".to_string()),
                groq_model: map.remove("groq_model").unwrap_or_default(),
                groq_api_key_set: !groq_api_key.trim().is_empty(),
                groq_api_key_hint: key_hint(&groq_api_key),
                groq_api_key,
                openrouter_api_key_set: !openrouter_api_key.trim().is_empty(),
                openrouter_api_key_hint: key_hint(&openrouter_api_key),
                openrouter_api_key,
                conversation_memory_turns: map
                    .remove("conversation_memory_turns")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(8),
                conversation_resume_minutes: map
                    .remove("conversation_resume_minutes")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(30),
                extraction_prompt: map
                    .remove("extraction_prompt")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| DEFAULT_EXTRACTION_PROMPT.to_string()),
                vad_mode: map
                    .remove("vad_mode")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "quality".to_string()),
                vad_trailing_silence_ms: map
                    .remove("vad_trailing_silence_ms")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(350),
                vad_min_speech_ms: map
                    .remove("vad_min_speech_ms")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(200),
                backchannel_enabled: map
                    .remove("backchannel_enabled")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(true),
                backchannel_phrase: map
                    .remove("backchannel_phrase")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "Sebentar ya".to_string()),
                // Left empty rather than defaulted to the stock list: an empty
                // list is what makes `backchannel_variants` fall back to the
                // singular phrase above, which is how a pre-0023 customized
                // phrase survives. Migration 0023 seeds the real default.
                backchannel_phrases: map.remove("backchannel_phrases").unwrap_or_default(),
                ack_phrase: map
                    .remove("ack_phrase")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "Yes bos!".to_string()),
                vocabulary_hints: map.remove("vocabulary_hints").unwrap_or_default(),
                default_language: map
                    .remove("default_language")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "indonesian".to_string()),
                wake_phrase: map
                    .remove("wake_phrase")
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "fatih".to_string()),
            })
        })
        .await
    }

    pub async fn update_config(&self, update: AppConfigUpdate) -> Result<AppConfig, DbError> {
        with_conn(self.conn.clone(), move |conn| {
            let tx = conn.unchecked_transaction()?;
            if let Some(v) = &update.system_prompt {
                set_config_value(&tx, "system_prompt", v)?;
            }
            if let Some(v) = &update.tts_voice {
                set_config_value(&tx, "tts_voice", v)?;
            }
            if let Some(v) = update.idle_timeout_seconds {
                set_config_value(&tx, "idle_timeout_seconds", &v.to_string())?;
            }
            if let Some(v) = update.wake_threshold {
                set_config_value(&tx, "wake_threshold", &v.to_string())?;
            }
            if let Some(v) = update.rag_document_similarity_threshold {
                set_config_value(&tx, "rag_document_similarity_threshold", &v.to_string())?;
            }
            if let Some(v) = update.rag_chunk_words {
                set_config_value(&tx, "rag_chunk_words", &v.to_string())?;
            }
            if let Some(v) = update.rag_chunk_overlap_words {
                set_config_value(&tx, "rag_chunk_overlap_words", &v.to_string())?;
            }
            if let Some(v) = update.rag_chunk_top_k {
                set_config_value(&tx, "rag_chunk_top_k", &v.to_string())?;
            }
            if let Some(v) = update.speaker_volume {
                set_config_value(&tx, "speaker_volume", &v.to_string())?;
            }
            if let Some(v) = update.mic_gain {
                set_config_value(&tx, "mic_gain", &v.to_string())?;
            }
            if let Some(v) = &update.llm_model_path {
                set_config_value(&tx, "llm_model_path", v)?;
            }
            if let Some(v) = &update.embedding_model_path {
                set_config_value(&tx, "embedding_model_path", v)?;
            }
            if let Some(v) = &update.asr_model_path {
                set_config_value(&tx, "asr_model_path", v)?;
            }
            if let Some(v) = &update.llm_backend {
                set_config_value(&tx, "llm_backend", v)?;
            }
            if let Some(v) = &update.openrouter_model {
                set_config_value(&tx, "openrouter_model", v)?;
            }
            if let Some(v) = &update.stt_backend {
                set_config_value(&tx, "stt_backend", v)?;
            }
            if let Some(v) = &update.openrouter_stt_model {
                set_config_value(&tx, "openrouter_stt_model", v)?;
            }
            if let Some(v) = &update.mcu_mode {
                set_config_value(&tx, "mcu_mode", v)?;
            }
            if let Some(v) = &update.mcu_port {
                set_config_value(&tx, "mcu_port", v)?;
            }
            if let Some(v) = update.mcu_baud {
                set_config_value(&tx, "mcu_baud", &v.to_string())?;
            }
            if let Some(v) = update.mcu_motion_from_llm {
                set_config_value(&tx, "mcu_motion_from_llm", if v { "1" } else { "0" })?;
            }
            if let Some(v) = &update.robot_mode {
                set_config_value(&tx, "robot_mode", v)?;
            }
            if let Some(v) = update.barge_in_enabled {
                set_config_value(&tx, "barge_in_enabled", if v { "1" } else { "0" })?;
            }
            if let Some(v) = &update.llm_device {
                set_config_value(&tx, "llm_device", v)?;
            }
            if let Some(v) = &update.stt_device {
                set_config_value(&tx, "stt_device", v)?;
            }
            if let Some(v) = &update.tts_device {
                set_config_value(&tx, "tts_device", v)?;
            }
            if let Some(v) = &update.rag_device {
                set_config_value(&tx, "rag_device", v)?;
            }
            if let Some(v) = &update.wakeword_device {
                set_config_value(&tx, "wakeword_device", v)?;
            }
            if let Some(v) = update.llm_temperature {
                set_config_value(&tx, "llm_temperature", &v.to_string())?;
            }
            if let Some(v) = update.llm_top_p {
                set_config_value(&tx, "llm_top_p", &v.to_string())?;
            }
            if let Some(v) = update.llm_max_tokens {
                set_config_value(&tx, "llm_max_tokens", &v.to_string())?;
            }
            if let Some(v) = update.llm_voice_max_tokens {
                set_config_value(&tx, "llm_voice_max_tokens", &v.to_string())?;
            }
            if let Some(v) = update.llm_n_ctx {
                set_config_value(&tx, "llm_n_ctx", &v.to_string())?;
            }
            if let Some(v) = update.tts_steps {
                set_config_value(&tx, "tts_steps", &v.to_string())?;
            }
            if let Some(v) = update.tts_first_chunk_steps {
                set_config_value(&tx, "tts_first_chunk_steps", &v.to_string())?;
            }
            if let Some(v) = update.tts_speed {
                set_config_value(&tx, "tts_speed", &v.to_string())?;
            }
            if let Some(v) = &update.tts_backend {
                set_config_value(&tx, "tts_backend", v)?;
            }
            if let Some(v) = &update.openrouter_tts_model {
                set_config_value(&tx, "openrouter_tts_model", v)?;
            }
            if let Some(v) = &update.openrouter_tts_voice {
                set_config_value(&tx, "openrouter_tts_voice", v)?;
            }
            // Order matters: an explicit clear wins over a submitted key, so
            // a form that posts both (stale field + "remove") still removes.
            if let Some(v) = &update.openrouter_api_key {
                if !v.trim().is_empty() {
                    set_config_value(&tx, "openrouter_api_key", v.trim())?;
                }
            }
            if update.clear_openrouter_api_key.unwrap_or(false) {
                set_config_value(&tx, "openrouter_api_key", "")?;
            }
            if let Some(v) = &update.groq_model {
                set_config_value(&tx, "groq_model", v)?;
            }
            if let Some(v) = &update.groq_api_key {
                if !v.trim().is_empty() {
                    set_config_value(&tx, "groq_api_key", v.trim())?;
                }
            }
            if update.clear_groq_api_key.unwrap_or(false) {
                set_config_value(&tx, "groq_api_key", "")?;
            }
            if let Some(v) = update.conversation_memory_turns {
                set_config_value(&tx, "conversation_memory_turns", &v.to_string())?;
            }
            if let Some(v) = update.conversation_resume_minutes {
                set_config_value(&tx, "conversation_resume_minutes", &v.to_string())?;
            }
            if let Some(v) = &update.extraction_prompt {
                set_config_value(&tx, "extraction_prompt", v)?;
            }
            if let Some(v) = &update.vad_mode {
                set_config_value(&tx, "vad_mode", v)?;
            }
            if let Some(v) = update.vad_trailing_silence_ms {
                set_config_value(&tx, "vad_trailing_silence_ms", &v.to_string())?;
            }
            if let Some(v) = update.vad_min_speech_ms {
                set_config_value(&tx, "vad_min_speech_ms", &v.to_string())?;
            }
            if let Some(v) = update.backchannel_enabled {
                set_config_value(&tx, "backchannel_enabled", if v { "1" } else { "0" })?;
            }
            if let Some(v) = &update.backchannel_phrases {
                set_config_value(&tx, "backchannel_phrases", v)?;
            }
            if let Some(v) = update.asr_temperature {
                set_config_value(&tx, "asr_temperature", &v.to_string())?;
            }
            if let Some(v) = update.rag_idle_unload_seconds {
                set_config_value(&tx, "rag_idle_unload_seconds", &v.to_string())?;
            }
            if let Some(v) = update.memory_budget_percent {
                set_config_value(&tx, "memory_budget_percent", &v.to_string())?;
            }
            if let Some(v) = &update.extraction_llm_model_path {
                set_config_value(&tx, "extraction_llm_model_path", v)?;
            }
            if let Some(v) = update.rag_metadata_weight {
                set_config_value(&tx, "rag_metadata_weight", &v.to_string())?;
            }
            if let Some(v) = &update.rag_context_mode {
                set_config_value(&tx, "rag_context_mode", v)?;
            }
            if let Some(v) = update.rag_min_candidates {
                set_config_value(&tx, "rag_min_candidates", &v.to_string())?;
            }
            if let Some(v) = update.rag_term_match_threshold {
                set_config_value(&tx, "rag_term_match_threshold", &v.to_string())?;
            }
            if let Some(v) = update.rag_term_match_top_n {
                set_config_value(&tx, "rag_term_match_top_n", &v.to_string())?;
            }
            if let Some(v) = update.deep_extraction_enabled {
                set_config_value(&tx, "deep_extraction_enabled", if v { "1" } else { "0" })?;
            }
            if let Some(v) = &update.last_extraction_report {
                set_config_value(&tx, "last_extraction_report", v)?;
            }
            if let Some(v) = &update.backchannel_phrase {
                set_config_value(&tx, "backchannel_phrase", v)?;
            }
            if let Some(v) = &update.ack_phrase {
                set_config_value(&tx, "ack_phrase", v)?;
            }
            if let Some(v) = &update.vocabulary_hints {
                set_config_value(&tx, "vocabulary_hints", v)?;
            }
            if let Some(v) = &update.default_language {
                set_config_value(&tx, "default_language", v)?;
            }
            if let Some(v) = &update.wake_phrase {
                set_config_value(&tx, "wake_phrase", v)?;
            }
            tx.commit()?;
            Ok(())
        })
        .await?;
        self.get_config().await
    }

    pub async fn list_documents(&self) -> Result<Vec<Document>, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, title, status, summary, topics, chunk_count, created_at,
                        awaiting_extraction
                 FROM documents ORDER BY created_at DESC",
            )?;
            let rows = stmt.query_map([], |row| {
                let status_str: String = row.get(2)?;
                let topics_json: Option<String> = row.get(4)?;
                Ok(Document {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    status: parse_document_status(&status_str, 2)?,
                    summary: row.get(3)?,
                    topics: topics_json
                        .and_then(|s| serde_json::from_str(&s).ok())
                        .unwrap_or_default(),
                    chunk_count: row.get(5)?,
                    created_at: row.get(6)?,
                    awaiting_extraction: row.get::<_, i64>(7)? != 0,
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await
    }

    pub async fn get_document(&self, id: &str) -> Result<Option<DocumentDetail>, DbError> {
        let id = id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let doc = conn.query_row(
                "SELECT id, title, status, summary, topics, chunk_count, created_at
                 FROM documents WHERE id = ?1",
                [&id],
                |row| {
                    let status_str: String = row.get(2)?;
                    let topics_json: Option<String> = row.get(4)?;
                    Ok(DocumentDetail {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        status: parse_document_status(&status_str, 2)?,
                        summary: row.get(3)?,
                        topics: topics_json
                            .and_then(|s| serde_json::from_str(&s).ok())
                            .unwrap_or_default(),
                        chunk_count: row.get(5)?,
                        created_at: row.get(6)?,
                        chunks: Vec::new(),
                    })
                },
            );
            let mut doc = match doc {
                Ok(d) => d,
                Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
                Err(e) => return Err(DbError::from(e)),
            };
            let mut stmt = conn.prepare(
                "SELECT id, chunk_index, text, summary, topics, entities
                 FROM document_chunks WHERE document_id = ?1 ORDER BY chunk_index",
            )?;
            let chunks = stmt
                .query_map([&doc.id], |row| {
                    let topics_json: String = row.get(4)?;
                    let entities_json: String = row.get(5)?;
                    Ok(DocumentChunk {
                        id: row.get(0)?,
                        chunk_index: row.get(1)?,
                        text: row.get(2)?,
                        summary: row.get(3)?,
                        topics: serde_json::from_str(&topics_json).unwrap_or_default(),
                        entities: serde_json::from_str(&entities_json).unwrap_or_default(),
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            doc.chunks = chunks;
            Ok(Some(doc))
        })
        .await
    }

    pub async fn delete_document(&self, id: &str) -> Result<bool, DbError> {
        let id = id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let affected = conn.execute("DELETE FROM documents WHERE id = ?1", [&id])?;
            Ok(affected > 0)
        })
        .await
    }

    /// Removes a document's chunks so it can be re-ingested with different
    /// chunking, keeping the `documents` row (and its id) intact.
    ///
    /// Cascades to `message_sources` (`chunk_id` is `ON DELETE CASCADE`), so
    /// stored citation rows for past answers go too. That costs nothing
    /// today — **`message_sources` is write-only**: nothing in the codebase
    /// ever SELECTs from it, and the "sources" the UI shows come from the live
    /// `rag_context` of that turn, not from this table. Worth knowing before
    /// anyone builds a citation-history feature on top of it.
    ///
    /// Returns how many chunks were removed so the caller can report it
    /// rather than doing this silently.
    pub async fn delete_document_chunks(&self, document_id: &str) -> Result<usize, DbError> {
        let id = document_id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let affected = conn.execute(
                "DELETE FROM document_chunks WHERE document_id = ?1",
                [&id],
            )?;
            Ok(affected)
        })
        .await
    }

    pub async fn list_voices(&self) -> Result<Vec<Voice>, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt =
                conn.prepare("SELECT id, display_name, language FROM voices ORDER BY display_name")?;
            let rows = stmt.query_map([], |row| {
                Ok(Voice {
                    id: row.get(0)?,
                    display_name: row.get(1)?,
                    language: row.get(2)?,
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await
    }

    /// Upserts the known voice list, e.g. from scanning the TTS voice assets
    /// directory at startup (see `database_schema.md`'s `voices` table note).
    pub async fn seed_voices(&self, voices: Vec<Voice>) -> Result<(), DbError> {
        with_conn(self.conn.clone(), move |conn| {
            for voice in &voices {
                conn.execute(
                    "INSERT INTO voices (id, display_name, language, sample_asset_path)
                     VALUES (?1, ?2, ?3, NULL)
                     ON CONFLICT(id) DO UPDATE SET
                        display_name = excluded.display_name,
                        language = excluded.language",
                    rusqlite::params![voice.id, voice.display_name, voice.language],
                )?;
            }
            Ok(())
        })
        .await
    }

    pub async fn list_conversation_messages(
        &self,
        conversation_id: &str,
    ) -> Result<Vec<Message>, DbError> {
        let conversation_id = conversation_id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, role, text, used_rag, created_at
                 FROM messages WHERE conversation_id = ?1 ORDER BY created_at",
            )?;
            let rows = stmt.query_map([&conversation_id], |row| {
                let role_str: String = row.get(1)?;
                let used_rag: i64 = row.get(3)?;
                Ok(Message {
                    id: row.get(0)?,
                    role: parse_message_role(&role_str, 1)?,
                    text: row.get(2)?,
                    used_rag: used_rag != 0,
                    created_at: row.get(4)?,
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await
    }

    pub async fn conversation_exists(&self, conversation_id: &str) -> Result<bool, DbError> {
        let conversation_id = conversation_id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM conversations WHERE id = ?1",
                [&conversation_id],
                |row| row.get(0),
            )?;
            Ok(count > 0)
        })
        .await
    }

    /// The most recent conversation on `channel` whose last message is
    /// newer than `within_minutes`, if any — used to let a new voice session
    /// pick up where the last one left off instead of starting blank (see
    /// `AppConfig::conversation_resume_minutes`).
    ///
    /// Conversations with no messages at all are skipped: an aborted session
    /// that never got a word in is not a topic worth resuming, and resuming
    /// it would just leak empty rows forward.
    pub async fn latest_active_conversation(
        &self,
        channel: &str,
        within_minutes: i64,
    ) -> Result<Option<String>, DbError> {
        if within_minutes <= 0 {
            return Ok(None);
        }
        let channel = channel.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let cutoff = format!("-{within_minutes} minutes");
            let id = conn
                .query_row(
                    "SELECT c.id
                     FROM conversations c
                     JOIN messages m ON m.conversation_id = c.id
                     WHERE c.channel = ?1
                     GROUP BY c.id
                     HAVING MAX(m.created_at) >= strftime('%Y-%m-%dT%H:%M:%fZ','now', ?2)
                     -- created_at only has millisecond resolution, so two
                     -- conversations touched in the same millisecond tie and
                     -- SQLite is free to return either. rowid breaks the tie
                     -- toward the one inserted later, which is what \"most
                     -- recent\" means here.
                     ORDER BY MAX(m.created_at) DESC, c.rowid DESC
                     LIMIT 1",
                    rusqlite::params![channel, cutoff],
                    |row| row.get::<_, String>(0),
                )
                .optional()?;
            Ok(id)
        })
        .await
    }

    pub async fn create_conversation(&self, channel: &str) -> Result<String, DbError> {
        let id = uuid::Uuid::new_v4().to_string();
        let channel = channel.to_string();
        let insert_id = id.clone();
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "INSERT INTO conversations (id, channel) VALUES (?1, ?2)",
                rusqlite::params![insert_id, channel],
            )?;
            Ok(())
        })
        .await?;
        Ok(id)
    }

    pub async fn create_message(
        &self,
        conversation_id: &str,
        role: MessageRole,
        text: String,
        raw_asr_text: Option<String>,
        used_rag: bool,
    ) -> Result<Message, DbError> {
        let id = uuid::Uuid::new_v4().to_string();
        let conversation_id = conversation_id.to_string();
        let insert_id = id.clone();
        let insert_text = text.clone();
        let created_at = with_conn(self.conn.clone(), move |conn| {
            conn.query_row(
                "INSERT INTO messages (id, conversation_id, role, text, raw_asr_text, used_rag)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 RETURNING created_at",
                rusqlite::params![
                    insert_id,
                    conversation_id,
                    role.as_str(),
                    insert_text,
                    raw_asr_text,
                    used_rag as i64
                ],
                |row| row.get::<_, String>(0),
            )
            .map_err(DbError::from)
        })
        .await?;

        Ok(Message {
            id,
            role,
            text,
            used_rag,
            created_at,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn create_document(
        &self,
        title: &str,
        source_filename: &str,
        mime_type: &str,
        content_hash: &str,
        storage_path: &str,
    ) -> Result<String, DbError> {
        let id = uuid::Uuid::new_v4().to_string();
        let insert_id = id.clone();
        let title = title.to_string();
        let source_filename = source_filename.to_string();
        let mime_type = mime_type.to_string();
        let content_hash = content_hash.to_string();
        let storage_path = storage_path.to_string();
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "INSERT INTO documents
                    (id, title, source_filename, mime_type, status, content_hash, storage_path)
                 VALUES (?1, ?2, ?3, ?4, 'pending', ?5, ?6)",
                rusqlite::params![
                    insert_id,
                    title,
                    source_filename,
                    mime_type,
                    content_hash,
                    storage_path
                ],
            )?;
            Ok(())
        })
        .await?;
        Ok(id)
    }

    pub async fn set_document_status(
        &self,
        id: &str,
        status: DocumentStatus,
        error_message: Option<&str>,
    ) -> Result<(), DbError> {
        let id = id.to_string();
        let status = status.as_str();
        let error_message = error_message.map(|s| s.to_string());
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "UPDATE documents SET status = ?1, error_message = ?2,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
                 WHERE id = ?3",
                rusqlite::params![status, error_message, id],
            )?;
            Ok(())
        })
        .await
    }

    /// Phase-2 variant of [`Self::finalize_document`] that leaves `language`
    /// alone.
    ///
    /// Language is detected once in phase 1 from the *raw* document text
    /// (`whatlang` over the whole thing), which phase 2 no longer has — it
    /// works from chunk summaries. Reusing `finalize_document` here would
    /// therefore need a language argument it cannot supply honestly, and
    /// passing "unknown" would silently overwrite a correct detection with a
    /// wrong one.
    #[allow(clippy::too_many_arguments)]
    pub async fn finalize_document_metadata(
        &self,
        id: &str,
        summary: &str,
        topics: &[String],
        keywords: &[String],
        summary_embedding: &[f32],
        chunk_count: i64,
    ) -> Result<(), DbError> {
        let id = id.to_string();
        let summary = summary.to_string();
        let topics_json =
            serde_json::to_string(topics).map_err(|e| DbError::Internal(e.to_string()))?;
        let keywords_json =
            serde_json::to_string(keywords).map_err(|e| DbError::Internal(e.to_string()))?;
        let embedding_blob = f32_slice_to_blob(summary_embedding);
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "UPDATE documents SET status = 'ready', summary = ?1, topics = ?2,
                    keywords = ?3, summary_embedding = ?4, chunk_count = ?5,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
                 WHERE id = ?6",
                rusqlite::params![
                    summary,
                    topics_json,
                    keywords_json,
                    embedding_blob,
                    chunk_count,
                    id
                ],
            )?;
            Ok(())
        })
        .await
    }

    /// Persists the document-level summary/topics/embedding and marks the
    /// document `ready`, once ingestion of all its chunks has finished.
    #[allow(clippy::too_many_arguments)]
    pub async fn finalize_document(
        &self,
        id: &str,
        summary: &str,
        topics: &[String],
        keywords: &[String],
        language: &str,
        summary_embedding: &[f32],
        chunk_count: i64,
    ) -> Result<(), DbError> {
        let id = id.to_string();
        let summary = summary.to_string();
        let topics_json =
            serde_json::to_string(topics).map_err(|e| DbError::Internal(e.to_string()))?;
        let keywords_json =
            serde_json::to_string(keywords).map_err(|e| DbError::Internal(e.to_string()))?;
        let language = language.to_string();
        let embedding_blob = f32_slice_to_blob(summary_embedding);
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "UPDATE documents SET status = 'ready', summary = ?1, topics = ?2,
                    keywords = ?3, language = ?4,
                    summary_embedding = ?5, chunk_count = ?6,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
                 WHERE id = ?7",
                rusqlite::params![
                    summary,
                    topics_json,
                    keywords_json,
                    language,
                    embedding_blob,
                    chunk_count,
                    id
                ],
            )?;
            Ok(())
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn insert_chunk(
        &self,
        document_id: &str,
        chunk_index: i64,
        text: &str,
        summary: &str,
        topics: &[String],
        entities: &[DocumentChunkEntity],
        embedding: &[f32],
    ) -> Result<String, DbError> {
        let id = uuid::Uuid::new_v4().to_string();
        let insert_id = id.clone();
        let document_id = document_id.to_string();
        let text = text.to_string();
        let summary = summary.to_string();
        let topics_json =
            serde_json::to_string(topics).map_err(|e| DbError::Internal(e.to_string()))?;
        let entities_json =
            serde_json::to_string(entities).map_err(|e| DbError::Internal(e.to_string()))?;
        let embedding_blob = f32_slice_to_blob(embedding);
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "INSERT INTO document_chunks
                    (id, document_id, chunk_index, text, summary, topics, entities, embedding)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                rusqlite::params![
                    insert_id,
                    document_id,
                    chunk_index,
                    text,
                    summary,
                    topics_json,
                    entities_json,
                    embedding_blob
                ],
            )?;
            Ok(())
        })
        .await?;
        Ok(id)
    }

    /// The language phase 1 detected for a document, for phase 2 (which has
    /// no raw text of its own to run detection over).
    pub async fn document_language(&self, id: &str) -> Result<Option<String>, DbError> {
        let id = id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let v: Option<String> = conn
                .query_row("SELECT language FROM documents WHERE id = ?1", [&id], |r| r.get(0))
                .optional()?;
            Ok(v)
        })
        .await
    }

    /// Terms already embedded, so ingestion only pays for genuinely new
    /// vocabulary. Returns the normalized term strings.
    pub async fn existing_term_set(&self) -> Result<std::collections::HashSet<String>, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt = conn.prepare("SELECT term FROM rag_terms")?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<std::collections::HashSet<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Every term vector, for the metadata filter's first stage.
    ///
    /// Read as plain blobs — no model involved — which is what lets the
    /// embedding engine stay lazy-loaded and idle-unloaded.
    pub async fn list_term_vectors(&self) -> Result<Vec<TermVector>, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt = conn.prepare("SELECT term, embedding FROM rag_terms")?;
            let rows = stmt
                .query_map([], |r| {
                    let blob: Vec<u8> = r.get(1)?;
                    Ok(TermVector {
                        term: r.get(0)?,
                        embedding: blob_to_f32_vec(&blob),
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Inserts term vectors, ignoring any that already exist.
    pub async fn insert_terms(&self, terms: Vec<TermVector>) -> Result<(), DbError> {
        if terms.is_empty() {
            return Ok(());
        }
        with_conn(self.conn.clone(), move |conn| {
            let tx = conn.unchecked_transaction()?;
            for t in &terms {
                tx.execute(
                    "INSERT OR IGNORE INTO rag_terms (term, embedding) VALUES (?1, ?2)",
                    rusqlite::params![t.term, f32_slice_to_blob(&t.embedding)],
                )?;
            }
            tx.commit()?;
            Ok(())
        })
        .await
    }

    /// Drops term vectors no longer referenced by any chunk.
    ///
    /// Without this the filter keeps matching questions against vocabulary
    /// from deleted documents, quietly steering retrieval toward content that
    /// no longer exists. Runs on the same events that rebuild the vector
    /// index (ingest, re-ingest, delete). Returns how many were removed.
    pub async fn prune_orphan_terms(&self) -> Result<usize, DbError> {
        let live: std::collections::HashSet<String> = self
            .list_all_chunks_with_embeddings()
            .await?
            .into_iter()
            .flat_map(|c| c.terms)
            .collect();
        with_conn(self.conn.clone(), move |conn| {
            let mut stmt = conn.prepare("SELECT term FROM rag_terms")?;
            let stored = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            drop(stmt);
            let mut removed = 0usize;
            let tx = conn.unchecked_transaction()?;
            for term in stored {
                if !live.contains(&term) {
                    tx.execute("DELETE FROM rag_terms WHERE term = ?1", [&term])?;
                    removed += 1;
                }
            }
            tx.commit()?;
            Ok(removed)
        })
        .await
    }

    /// Stores a chunk's metadata vector, leaving its text and text vector
    /// alone.
    pub async fn set_chunk_metadata_embedding(
        &self,
        chunk_id: &str,
        embedding: &[f32],
    ) -> Result<(), DbError> {
        let chunk_id = chunk_id.to_string();
        let blob = f32_slice_to_blob(embedding);
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "UPDATE document_chunks SET metadata_embedding = ?2 WHERE id = ?1",
                rusqlite::params![chunk_id, blob],
            )?;
            Ok(())
        })
        .await
    }

    /// Marks a document as having finished phase 1 (chunks + embeddings) but
    /// still needing phase 2 (LLM summaries/topics/entities).
    pub async fn set_awaiting_extraction(&self, id: &str, awaiting: bool) -> Result<(), DbError> {
        let id = id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "UPDATE documents SET awaiting_extraction = ?2 WHERE id = ?1",
                rusqlite::params![id, if awaiting { 1 } else { 0 }],
            )?;
            Ok(())
        })
        .await
    }

    /// `(id, title)` of every document waiting on deep extraction, oldest
    /// first so a queue that built up over several uploads is worked through
    /// in the order they arrived.
    pub async fn list_documents_awaiting_extraction(&self) -> Result<Vec<(String, String)>, DbError> {
        with_conn(self.conn.clone(), move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, title FROM documents
                 WHERE awaiting_extraction = 1
                 ORDER BY created_at ASC, rowid ASC",
            )?;
            let rows = stmt
                .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// `(chunk id, text)` for one document, in order — the input to phase 2.
    ///
    /// Returns every chunk, not just those missing a summary: re-running deep
    /// extraction with a better model should be able to *replace* metadata
    /// produced by a weaker one, which is most of the point of having the
    /// setting at all.
    pub async fn list_chunk_texts(&self, document_id: &str) -> Result<Vec<(String, String)>, DbError> {
        let document_id = document_id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, text FROM document_chunks
                 WHERE document_id = ?1 ORDER BY chunk_index ASC",
            )?;
            let rows = stmt
                .query_map([document_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Writes phase-2 metadata onto an existing chunk, leaving its text and
    /// embedding untouched — those were settled in phase 1 and re-embedding
    /// would invalidate the router index for no benefit.
    pub async fn update_chunk_metadata(
        &self,
        chunk_id: &str,
        summary: &str,
        topics: &[String],
        entities: &[DocumentChunkEntity],
    ) -> Result<(), DbError> {
        let chunk_id = chunk_id.to_string();
        let summary = summary.to_string();
        let topics_json =
            serde_json::to_string(topics).map_err(|e| DbError::Internal(e.to_string()))?;
        let entities_json =
            serde_json::to_string(entities).map_err(|e| DbError::Internal(e.to_string()))?;
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "UPDATE document_chunks SET summary = ?2, topics = ?3, entities = ?4 WHERE id = ?1",
                rusqlite::params![chunk_id, summary, topics_json, entities_json],
            )?;
            Ok(())
        })
        .await
    }

    /// Loads every `ready` document's summary + embedding, for building the
    /// in-memory RAG router index at startup (architecture.md §6.3).
    pub async fn list_document_summaries_with_embeddings(
        &self,
    ) -> Result<Vec<EmbeddedDocumentSummary>, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, title, summary, summary_embedding FROM documents
                 WHERE status = 'ready' AND summary_embedding IS NOT NULL",
            )?;
            let rows = stmt.query_map([], |row| {
                let embedding_blob: Vec<u8> = row.get(3)?;
                Ok(EmbeddedDocumentSummary {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    summary: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                    embedding: blob_to_f32_vec(&embedding_blob),
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await
    }

    /// Loads every chunk's text + embedding, for building the in-memory RAG
    /// retrieval index at startup.
    pub async fn list_all_chunks_with_embeddings(&self) -> Result<Vec<EmbeddedChunk>, DbError> {
        with_conn(self.conn.clone(), |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, document_id, text, embedding, summary, topics, entities,
                        metadata_embedding
                 FROM document_chunks",
            )?;
            let rows = stmt.query_map([], |row| {
                let embedding_blob: Vec<u8> = row.get(3)?;
                let topics_json: Option<String> = row.get(5)?;
                let entities_json: Option<String> = row.get(6)?;
                let meta_blob: Option<Vec<u8>> = row.get(7)?;

                // The posting list is derived here rather than stored: the
                // chunk row already carries the topics/entities JSON, so
                // deriving keeps one source of truth for term membership and
                // means a re-extraction cannot leave a stale mapping behind.
                let mut terms: Vec<String> = Vec::new();
                if let Some(json) = &topics_json {
                    if let Ok(list) = serde_json::from_str::<Vec<String>>(json) {
                        terms.extend(list.iter().map(|t| normalize_term(t)));
                    }
                }
                if let Some(json) = &entities_json {
                    if let Ok(list) = serde_json::from_str::<Vec<DocumentChunkEntity>>(json) {
                        terms.extend(list.iter().map(|e| normalize_term(&e.text)));
                    }
                }
                terms.retain(|t| !t.is_empty());
                terms.sort();
                terms.dedup();

                Ok(EmbeddedChunk {
                    id: row.get(0)?,
                    document_id: row.get(1)?,
                    text: row.get(2)?,
                    embedding: blob_to_f32_vec(&embedding_blob),
                    summary: row.get::<_, Option<String>>(4)?.unwrap_or_default(),
                    terms,
                    // An all-zero or empty blob means "not extracted yet";
                    // treat it as absent rather than as a zero vector, which
                    // would score 0.0 against everything and silently drag
                    // every blended score down.
                    metadata_embedding: meta_blob
                        .map(|b| blob_to_f32_vec(&b))
                        .filter(|v| !v.is_empty()),
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await
    }

    /// The most recently active conversation's last `limit` messages
    /// (chronological order), for the `/` dashboard's "recent conversation
    /// summary" (ui_architecture.md §2.1). "Most recently active" = most
    /// recent message timestamp, falling back to `started_at` for an empty
    /// conversation.
    pub async fn recent_conversation_summary(
        &self,
        limit: i64,
    ) -> Result<Option<RecentConversation>, DbError> {
        let conv = with_conn(self.conn.clone(), |conn| {
            conn.query_row(
                "SELECT c.id, c.channel FROM conversations c
                 ORDER BY (SELECT MAX(created_at) FROM messages m WHERE m.conversation_id = c.id) DESC,
                          c.started_at DESC
                 LIMIT 1",
                [],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()
            .map_err(DbError::from)
        })
        .await?;

        let Some((conversation_id, channel)) = conv else {
            return Ok(None);
        };

        let query_id = conversation_id.clone();
        let mut messages = with_conn(self.conn.clone(), move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, role, text, used_rag, created_at FROM messages
                 WHERE conversation_id = ?1 ORDER BY created_at DESC LIMIT ?2",
            )?;
            let rows = stmt.query_map(rusqlite::params![query_id, limit], |row| {
                let role_str: String = row.get(1)?;
                let used_rag: i64 = row.get(3)?;
                Ok(Message {
                    id: row.get(0)?,
                    role: parse_message_role(&role_str, 1)?,
                    text: row.get(2)?,
                    used_rag: used_rag != 0,
                    created_at: row.get(4)?,
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await?;
        messages.reverse();

        Ok(Some(RecentConversation {
            conversation_id,
            channel,
            messages,
        }))
    }

    pub async fn create_message_source(
        &self,
        message_id: &str,
        chunk_id: &str,
        similarity_score: f32,
    ) -> Result<(), DbError> {
        let message_id = message_id.to_string();
        let chunk_id = chunk_id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            conn.execute(
                "INSERT INTO message_sources (message_id, chunk_id, similarity_score)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(message_id, chunk_id) DO NOTHING",
                rusqlite::params![message_id, chunk_id, similarity_score as f64],
            )?;
            Ok(())
        })
        .await
    }

    /// Builds the `GET /api/documents/{id}/extracted` view: document-level
    /// fields plus every chunk's entities aggregated into the fixed NER
    /// taxonomy (unrecognized/non-matching labels are dropped rather than
    /// On-disk location and MIME type of a document's *original* uploaded
    /// file, for serving it back so the user can read the source rather than
    /// only its extracted text. `None` if the document doesn't exist;
    /// `storage_path` is `None` for rows written before it was recorded.
    pub async fn get_document_file(
        &self,
        id: &str,
    ) -> Result<Option<(Option<String>, String, String)>, DbError> {
        let doc_id = id.to_string();
        with_conn(self.conn.clone(), move |conn| {
            conn.query_row(
                "SELECT storage_path, mime_type, source_filename FROM documents WHERE id = ?1",
                [&doc_id],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()
            .map_err(DbError::from)
        })
        .await
    }

    /// bucketed elsewhere, since the target shape has no catch-all field).
    pub async fn get_extracted_metadata(
        &self,
        id: &str,
    ) -> Result<Option<ExtractedDocumentMetadata>, DbError> {
        let doc_id = id.to_string();
        let row = with_conn(self.conn.clone(), move |conn| {
            conn.query_row(
                "SELECT source_filename, content_hash, storage_path, language, keywords, topics
                 FROM documents WHERE id = ?1",
                [&doc_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, Option<String>>(5)?,
                    ))
                },
            )
            .optional()
            .map_err(DbError::from)
        })
        .await?;

        let Some((filename, hash, location, language, keywords_json, topics_json)) = row else {
            return Ok(None);
        };

        let keywords: Vec<String> = keywords_json
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let topics: Vec<String> = topics_json
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let query_id = id.to_string();
        let entities_json_list = with_conn(self.conn.clone(), move |conn| {
            let mut stmt =
                conn.prepare("SELECT entities FROM document_chunks WHERE document_id = ?1")?;
            let rows = stmt.query_map([&query_id], |row| row.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>().map_err(DbError::from)
        })
        .await?;

        let mut ner = NerCategories::default();
        for entities_json in entities_json_list {
            let Ok(entities) = serde_json::from_str::<Vec<DocumentChunkEntity>>(&entities_json)
            else {
                continue;
            };
            for e in entities {
                let bucket = match e.label.to_uppercase().as_str() {
                    "PERSON" => &mut ner.person,
                    "ORG" | "ORGANIZATION" => &mut ner.org,
                    "GPE" | "LOCATION" | "LOC" => &mut ner.gpe,
                    "DATE" => &mut ner.date,
                    "MONEY" | "CURRENCY" => &mut ner.money,
                    _ => continue,
                };
                if !bucket.contains(&e.text) {
                    bucket.push(e.text);
                }
            }
        }

        Ok(Some(ExtractedDocumentMetadata {
            hash: hash.unwrap_or_default(),
            filename,
            location: location.unwrap_or_default(),
            keywords,
            language: language.unwrap_or_else(|| "unknown".to_string()),
            ner,
            topics,
        }))
    }
}

fn f32_slice_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn blob_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
