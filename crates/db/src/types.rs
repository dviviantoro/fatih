use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DocumentStatus {
    Pending,
    Processing,
    Ready,
    Failed,
}

impl DocumentStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub status: DocumentStatus,
    pub summary: Option<String>,
    pub topics: Vec<String>,
    pub chunk_count: i64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct DocumentChunkEntity {
    pub text: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DocumentChunk {
    pub id: String,
    pub chunk_index: i64,
    pub text: String,
    pub summary: String,
    pub topics: Vec<String>,
    pub entities: Vec<DocumentChunkEntity>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DocumentDetail {
    pub id: String,
    pub title: String,
    pub status: DocumentStatus,
    pub summary: Option<String>,
    pub topics: Vec<String>,
    pub chunk_count: i64,
    pub created_at: String,
    pub chunks: Vec<DocumentChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AppConfig {
    pub system_prompt: String,
    pub tts_voice: String,
    pub idle_timeout_seconds: i64,
    pub wake_threshold: f64,
    pub rag_document_similarity_threshold: f64,
    pub rag_chunk_top_k: i64,
    /// Playback gain applied to everything sent to the speaker (1.0 =
    /// unchanged, 0.0 = mute). Read fresh on every wake, same as
    /// `tts_voice` (see `orchestrator::play_ack`'s hot-reload note).
    pub speaker_volume: f64,
    /// Absolute path to a `.gguf` file to load instead of `config.toml`'s
    /// `[models] llm_gguf_path`. Empty = use the config.toml default. Model
    /// paths are explicitly NOT hot-reloadable (CLAUDE.md) — this takes
    /// effect on the next `robot-server` restart.
    pub llm_model_path: String,
    /// Same as `llm_model_path`, for the RAG embedding `.onnx` model.
    pub embedding_model_path: String,
    /// Which engine answers: `"local"` (the llama.cpp model loaded from
    /// `config.toml`, the default) or `"openrouter"` (a cloud model).
    ///
    /// **Selecting `"openrouter"` sends prompts, conversation history, and any
    /// retrieved document excerpts off the device** — it is the one setting
    /// that opts out of this platform's offline guarantee. Selecting it
    /// without both a key and a model falls back to local at runtime; see
    /// `llm::Backend::from_config`.
    pub llm_backend: String,
    /// OpenRouter API key. **Never serialized** — `GET /api/config` exposes
    /// only [`Self::openrouter_api_key_set`] and
    /// [`Self::openrouter_api_key_hint`], so the secret is not handed back to
    /// every browser tab that loads the config page. Read internally via
    /// `get_config` as normal.
    #[serde(skip_serializing)]
    pub openrouter_api_key: String,
    /// Whether a key is stored, so the UI can say "set" without seeing it.
    /// Derived in `get_config`; not settable through `AppConfigUpdate`.
    #[serde(default)]
    pub openrouter_api_key_set: bool,
    /// Last four characters of the stored key (e.g. `"…8f2a"`), enough to tell
    /// two keys apart without revealing either. Empty when none is stored.
    #[serde(default)]
    pub openrouter_api_key_hint: String,
    /// Fully-qualified OpenRouter model id, e.g.
    /// `"anthropic/claude-3.5-sonnet"`. Only meaningful when
    /// [`Self::llm_backend`] is `"openrouter"`.
    pub openrouter_model: String,
    /// Which engine transcribes speech: `"local"` (the bundled
    /// `whisper-server`, the default) or `"openrouter"`.
    ///
    /// **Selecting `"openrouter"` uploads recorded audio off the device** —
    /// every utterance the robot hears. Falls back to local when not fully
    /// configured, and a failed cloud request retries locally rather than
    /// dropping the turn. See `asr::Backend::from_config`.
    pub stt_backend: String,
    /// OpenRouter model id used for transcription when [`Self::stt_backend`]
    /// is `"openrouter"`. Must be a model that accepts audio input.
    pub openrouter_stt_model: String,
    /// Which engine synthesizes speech: `"local"` (Supertonic on this device,
    /// the default) or `"openrouter"`.
    ///
    /// **Selecting `"openrouter"` sends the text of every spoken reply off the
    /// device.** Falls back to local when not fully configured, and a failed
    /// cloud request falls back to the local voice for that chunk rather than
    /// leaving the robot silent. See `tts::Backend::from_config`.
    pub tts_backend: String,
    /// OpenRouter model id used for speech when [`Self::tts_backend`] is
    /// `"openrouter"`, e.g. `"openai/gpt-4o-mini-tts"`.
    pub openrouter_tts_model: String,
    /// Provider-side voice name for cloud speech (`alloy`, `nova`, ...).
    /// Distinct from [`Self::tts_voice`], which picks a local Supertonic
    /// style and has no meaning to a cloud provider.
    pub openrouter_tts_voice: String,
    /// Microcontroller link: `"off"` (default), `"serial"`, or `"simulated"`.
    /// Restart-only — the port is opened once at startup.
    pub mcu_mode: String,
    /// Serial device for `mcu_mode = "serial"`, e.g. `/dev/ttyUSB0`.
    pub mcu_port: String,
    pub mcu_baud: u32,
    /// Let the assistant choose gestures itself by emitting a command block
    /// with its reply. **Off by default**: this hands physical actuators to a
    /// language model, so it is an explicit opt-in. Commands are clamped and
    /// time-bounded regardless — see the `mcu` crate.
    pub mcu_motion_from_llm: bool,
    /// How a turn starts: `"wake_word"` (default) requires the wake word;
    /// `"natural"` treats any segmented speech as a question, so you can just
    /// talk to the robot.
    ///
    /// Natural mode is only appropriate where the robot isn't exposed to
    /// background conversation — everything it hears becomes a turn.
    pub robot_mode: String,
    /// Whether saying the wake word during a spoken reply cuts it off.
    ///
    /// Deliberately wake-word gated rather than any-speech: this board has no
    /// acoustic echo cancellation, so a VAD/energy trigger with the mic live
    /// during playback would fire on the robot's own voice. The trained
    /// detector won't, because the robot never says its own wake word.
    pub barge_in_enabled: bool,
    /// Compute device for the **offline** LLM: `"gpu"` (default) or `"cpu"`.
    /// Restart-only — the device is fixed when the model loads. Has no effect
    /// when [`Self::llm_backend`] is `"openrouter"`.
    pub llm_device: String,
    /// Compute device for the offline speech-to-text engine. Restart-only.
    pub stt_device: String,
    /// Compute device for the offline text-to-speech engine. Restart-only.
    pub tts_device: String,
    /// How many recent user+assistant exchanges to replay into the prompt,
    /// so the assistant follows the thread of a conversation instead of
    /// answering each utterance cold. Applies to every path (typed chat,
    /// browser voice, phone push-to-talk, physical hands-free loop).
    /// `0` = one-shot: no history at all. Larger values remember more but
    /// make every prompt longer, which costs latency on this board — and
    /// history is still trimmed further if it would overflow the model's
    /// context window. See [`Self::conversation_resume_minutes`], which
    /// controls whether a *new session* continues the previous conversation
    /// at all.
    pub conversation_memory_turns: i64,
    /// When a new **voice** session starts (a `/ws/voice` or `/ptt` connect,
    /// or the physical loop coming up after a restart), resume the most
    /// recent voice conversation instead of starting a blank one — but only
    /// if its last message is newer than this many minutes. `0` = always
    /// start fresh. This is what makes memory survive a dropped WebSocket:
    /// a phone that backgrounds the `/ptt` tab reconnects into the same
    /// conversation rather than losing the topic.
    pub conversation_resume_minutes: i64,
    /// Same as `llm_model_path`, for the whisper.cpp ASR model (`.bin`)
    /// handed to the `whisper-server` subprocess — overrides `config.toml`'s
    /// `[models] whisper_model_path`. Empty = use the config.toml default.
    /// Also restart-only: the subprocess is spawned once at startup with its
    /// model already chosen.
    pub asr_model_path: String,
    /// System prompt used for per-chunk NER/topic/summary extraction during
    /// document ingestion. Must keep asking for the same JSON schema
    /// (`entities`/`topics`/`keywords`/`summary`) or extraction will
    /// silently fall back to empty metadata for every chunk. Defaults to
    /// [`DEFAULT_EXTRACTION_PROMPT`].
    pub extraction_prompt: String,
    /// `webrtc-vad` aggressiveness mode used for wake-phrase and
    /// question-listening speech detection: one of `"quality"` (least
    /// aggressive/most sensitive — the default, best for a mic that isn't
    /// right next to your mouth), `"low_bitrate"`, `"aggressive"`, or
    /// `"very_aggressive"` (most aggressive/least sensitive — requires loud,
    /// close-talking speech, but rejects room noise hardest). Read fresh on
    /// every wake, same as `speaker_volume`.
    pub vad_mode: String,
    /// What the robot says the instant it wakes, before it has heard the
    /// question. Synthesized once per voice and cached (see
    /// `orchestrator::play_ack`), so changing this takes effect on the next
    /// wake, not immediately.
    pub ack_phrase: String,
    /// Comma-separated list of words the ASR transcript should be
    /// fuzzy-snapped to, for vocabulary the robot hears often but whisper
    /// keeps misspelling (e.g. "Tazakka" catching "tajaka"/"tazaja"/...).
    /// Empty = no correction applied. Read fresh on every transcription.
    pub vocabulary_hints: String,
    /// One of [`DEFAULT_LANGUAGES`] ("indonesian"/"english"/"arabic") — the
    /// language every response flow (hands-free voice, phone mic, browser
    /// voice, typed chat) prefers by default. Applied as a directive
    /// appended to `system_prompt` (see [`language_directive`]) and as the
    /// TTS phonemization language for spoken replies and the wake
    /// acknowledgement phrase. The model still matches a user who's clearly
    /// writing/speaking in one of the other two supported languages — this
    /// is a default, not an exclusive lock. Read fresh on every turn, same
    /// as `speaker_volume`/`vad_mode`.
    pub default_language: String,
    /// Target phrase for the *spoken-fallback* wake detector
    /// (`orchestrator::wake_phrase`'s fuzzy match over ASR transcripts) —
    /// distinct from the primary openWakeWord ONNX model, which keeps
    /// listening for whatever phrase it was actually trained on ("fatih" for
    /// this deployment's `wakeword_v1.onnx`) regardless of this setting,
    /// since that requires an offline retrain to change (see CLAUDE.md).
    /// Changing this field does not replace the trained phrase — it adds an
    /// alias the slower ASR-backup path also wakes on, fuzzy-matched the
    /// same forgiving way "fatih" itself is. Defaults to `"fatih"`.
    pub wake_phrase: String,
}

/// The only default-language choices exposed in `/config` — kept in sync
/// with `asr::ALLOWED_LANGUAGES` (whisper is only trusted to transcribe
/// these three, per that constant's doc comment) and with `tts`'s
/// phonemization language codes via `orchestrator`'s own code mapping.
pub const DEFAULT_LANGUAGES: &[&str] = &["indonesian", "english", "arabic"];

/// A short instruction appended to `AppConfig.system_prompt` so every LLM
/// call — hands-free voice, phone mic, browser voice, and typed chat alike
/// — is nudged toward `default_language`, while still letting the model
/// match a user who's clearly writing/speaking in one of the other two
/// supported languages. Additive: never replaces or edits whatever the
/// user has written into `system_prompt` themselves. Unrecognized values
/// fall back to Indonesian, matching `default_language`'s own fallback in
/// [`crate::Db::get_config`].
pub fn language_directive(default_language: &str) -> String {
    let (name, others) = match default_language {
        "english" => ("English", "Bahasa Indonesia or Arabic"),
        "arabic" => ("Arabic", "Bahasa Indonesia or English"),
        _ => ("Bahasa Indonesia", "English or Arabic"),
    };
    format!(
        "\n\nDefault language: reply in {name} unless the user's message is clearly written or \
         spoken in {others}, in which case match theirs instead."
    )
}

#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
pub struct AppConfigUpdate {
    pub system_prompt: Option<String>,
    pub tts_voice: Option<String>,
    pub idle_timeout_seconds: Option<i64>,
    pub wake_threshold: Option<f64>,
    pub rag_document_similarity_threshold: Option<f64>,
    pub rag_chunk_top_k: Option<i64>,
    pub speaker_volume: Option<f64>,
    pub llm_model_path: Option<String>,
    pub embedding_model_path: Option<String>,
    pub asr_model_path: Option<String>,
    pub llm_backend: Option<String>,
    pub openrouter_model: Option<String>,
    pub stt_backend: Option<String>,
    pub openrouter_stt_model: Option<String>,
    pub tts_backend: Option<String>,
    pub openrouter_tts_model: Option<String>,
    pub openrouter_tts_voice: Option<String>,
    pub mcu_mode: Option<String>,
    pub mcu_port: Option<String>,
    pub mcu_baud: Option<u32>,
    pub mcu_motion_from_llm: Option<bool>,
    pub robot_mode: Option<String>,
    pub barge_in_enabled: Option<bool>,
    pub llm_device: Option<String>,
    pub stt_device: Option<String>,
    pub tts_device: Option<String>,
    /// A new API key to store. An **empty string means "leave the stored key
    /// alone"**, so saving the config form without retyping the secret does
    /// not wipe it. Use [`Self::clear_openrouter_api_key`] to actually remove it.
    pub openrouter_api_key: Option<String>,
    /// Explicitly delete the stored API key. Separate from
    /// [`Self::openrouter_api_key`] precisely so that "I didn't retype it" and
    /// "I want it gone" can't be confused for one another.
    pub clear_openrouter_api_key: Option<bool>,
    pub conversation_memory_turns: Option<i64>,
    pub conversation_resume_minutes: Option<i64>,
    pub extraction_prompt: Option<String>,
    pub vad_mode: Option<String>,
    pub ack_phrase: Option<String>,
    pub vocabulary_hints: Option<String>,
    pub default_language: Option<String>,
    pub wake_phrase: Option<String>,
}

/// Built-in per-chunk extraction prompt, used whenever `app_config`'s
/// `extraction_prompt` is unset or blank. Kept here (not in `rag`, which
/// depends on `db`) so `db::get_config` can fall back to it without a
/// circular crate dependency; `rag::ingest` re-exports it as `CHUNK_PROMPT`.
///
/// Entity labels are a fixed, standard NER taxonomy (not open-ended) so
/// `db::get_extracted_metadata` can group them into `GET
/// /api/documents/{id}/extracted`'s fixed `ner: {PERSON, ORG, GPE, DATE,
/// MONEY}` shape without a lossy free-text-label mapping step.
pub const DEFAULT_EXTRACTION_PROMPT: &str = "You are a document analysis assistant. Given a chunk of text, \
respond with ONLY a single JSON object (no markdown fences, no commentary) matching exactly \
this schema: {\"entities\": [{\"text\": string, \"label\": string}], \"topics\": [string, string], \
\"keywords\": [string, string, string], \"summary\": string}. \"entities\" are named entities \
mentioned in the text; \"label\" MUST be exactly one of: PERSON (named individuals), ORG \
(organizations/institutions/companies), GPE (countries/cities/geopolitical locations), DATE \
(date/time references), MONEY (currency amounts) — omit any entity that doesn't clearly fit one \
of these five categories. \"topics\" is 2-3 short high-level theme tags. \"keywords\" is 3-6 \
specific key terms or short phrases from the text (more granular than topics). \"summary\" is \
1-2 sentences. If the text contains none of something, use an empty list.";

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Voice {
    pub id: String,
    pub display_name: String,
    pub language: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    User,
    Assistant,
    System,
}

impl MessageRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::System => "system",
        }
    }
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Message {
    pub id: String,
    pub role: MessageRole,
    pub text: String,
    pub used_rag: bool,
    pub created_at: String,
}

/// The trailing slice of `history` to replay into the prompt, honoring
/// `AppConfig::conversation_memory_turns` (one "turn" = one user message
/// plus its assistant reply, so the message budget is `2 * turns`).
///
/// Lives here, not in either caller, because `api::routes::chat` and
/// `orchestrator` build prompts separately and must window history
/// *identically* — otherwise typed chat and voice would remember different
/// amounts of the same conversation.
///
/// The window is snapped forward to start on a `user` message: cutting into
/// the middle of an exchange would open the replayed history with a reply
/// whose question is missing, which reads to the model as the assistant
/// having said something unprompted. Callers still apply their own `n_ctx`
/// trimming afterwards — this bounds *intent*, that bounds *capacity*.
pub fn history_window(history: &[Message], turns: i64) -> &[Message] {
    if turns <= 0 {
        return &[];
    }
    let budget = (turns as usize).saturating_mul(2);
    let mut start = history.len().saturating_sub(budget);
    while start < history.len() && history[start].role != MessageRole::User {
        start += 1;
    }
    &history[start..]
}

/// A document-level summary + embedding, for building the in-memory RAG
/// router index at startup (`architecture.md` §6.3).
#[derive(Debug, Clone)]
pub struct EmbeddedDocumentSummary {
    pub id: String,
    pub title: String,
    pub summary: String,
    pub embedding: Vec<f32>,
}

/// A chunk + embedding, for building the in-memory RAG retrieval index.
#[derive(Debug, Clone)]
pub struct EmbeddedChunk {
    pub id: String,
    pub document_id: String,
    pub text: String,
    pub embedding: Vec<f32>,
}

/// The most recently active conversation's last few turns, for the `/`
/// dashboard's "recent conversation summary" (ui_architecture.md §2.1).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct RecentConversation {
    pub conversation_id: String,
    pub channel: String,
    pub messages: Vec<Message>,
}

/// Named-entity groups using a fixed, standard taxonomy — deliberately a
/// closed set of fields (not a generic map) to match a specific downstream
/// consumer's expected JSON shape for `GET /api/documents/{id}/extracted`.
#[derive(Debug, Clone, Default, Serialize, ToSchema)]
pub struct NerCategories {
    #[serde(rename = "PERSON")]
    pub person: Vec<String>,
    #[serde(rename = "ORG")]
    pub org: Vec<String>,
    #[serde(rename = "GPE")]
    pub gpe: Vec<String>,
    #[serde(rename = "DATE")]
    pub date: Vec<String>,
    #[serde(rename = "MONEY")]
    pub money: Vec<String>,
}

/// Document-level "extracted metadata" view, aggregated from the document
/// row + all its chunks' entities. A distinct shape from [`DocumentDetail`]
/// (which is our internal, chunk-by-chunk representation) — this one exists
/// specifically to match an external consumer's expected schema.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ExtractedDocumentMetadata {
    pub hash: String,
    pub filename: String,
    pub location: String,
    pub keywords: Vec<String>,
    pub language: String,
    pub ner: NerCategories,
    pub topics: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: MessageRole, text: &str) -> Message {
        Message {
            id: text.to_string(),
            role,
            text: text.to_string(),
            used_rag: false,
            created_at: String::new(),
        }
    }

    /// user/assistant pairs: u1,a1,u2,a2,...
    fn history(pairs: usize) -> Vec<Message> {
        (1..=pairs)
            .flat_map(|i| {
                [
                    msg(MessageRole::User, &format!("u{i}")),
                    msg(MessageRole::Assistant, &format!("a{i}")),
                ]
            })
            .collect()
    }

    #[test]
    fn zero_turns_means_one_shot() {
        assert!(history_window(&history(3), 0).is_empty());
    }

    #[test]
    fn negative_turns_treated_as_zero() {
        assert!(history_window(&history(3), -1).is_empty());
    }

    #[test]
    fn keeps_everything_when_history_is_shorter_than_the_window() {
        let h = history(2);
        assert_eq!(history_window(&h, 8).len(), 4);
    }

    #[test]
    fn keeps_only_the_most_recent_turns() {
        let h = history(5);
        let w = history_window(&h, 2);
        assert_eq!(w.len(), 4);
        assert_eq!(w[0].text, "u4");
        assert_eq!(w[3].text, "a5");
    }

    #[test]
    fn window_always_starts_on_a_user_message() {
        // Leading assistant message (e.g. history that begins mid-exchange)
        // must not become the first replayed message.
        let mut h = vec![msg(MessageRole::Assistant, "orphan")];
        h.extend(history(2));
        let w = history_window(&h, 2);
        assert_eq!(w[0].role, MessageRole::User);
        assert_eq!(w[0].text, "u1");
    }

    #[test]
    fn odd_history_still_snaps_forward_to_a_user_message() {
        // u1,a1,u2 — a 1-turn window would start at "a1"; snap to "u2".
        let mut h = history(1);
        h.push(msg(MessageRole::User, "u2"));
        let w = history_window(&h, 1);
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].text, "u2");
    }

    #[test]
    fn empty_history_is_fine() {
        assert!(history_window(&[], 8).is_empty());
    }
}
