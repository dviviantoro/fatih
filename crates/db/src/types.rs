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
    /// Chunked and embedded (so searchable) but still without LLM-written
    /// summary/topics/entities — see migration 0026. Drives the "run deep
    /// extraction" prompt on the knowledge page.
    #[serde(default)]
    pub awaiting_extraction: bool,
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
    /// Words per document chunk at ingestion. Smaller chunks retrieve more
    /// precisely *and* shrink the prompt the model must read before it can
    /// start answering — prefill scales linearly with tokens, and prefill is
    /// most of the gap between the user finishing and the robot speaking.
    /// **Restart-free but re-ingestion-gated**: existing chunks keep the
    /// boundaries they were created with.
    pub rag_chunk_words: i64,
    /// Overlap between consecutive chunks, in words. Keep near 20% of
    /// [`Self::rag_chunk_words`]: at small chunk sizes a fact spans a
    /// boundary far more often, and too little overlap loses it entirely.
    pub rag_chunk_overlap_words: i64,
    /// Playback gain applied to everything sent to the speaker (1.0 =
    /// unchanged, 0.0 = mute). Read fresh on every wake, same as
    /// `tts_voice` (see `orchestrator::play_ack`'s hot-reload note).
    pub speaker_volume: f64,
    /// Digital gain applied to everything captured from the mic (1.0 =
    /// unchanged), before VAD/wake-word/ASR ever see it. Applied once per
    /// wake, same as `speaker_volume`.
    ///
    /// **Default 1.0, and raise it only with evidence.** The measured
    /// reference for this deployment's mic is real speech peaking at
    /// ~13821/32767 (42% of full scale) with no gain at all — already
    /// ideal for whisper — while its *silence* floor sits at ~200. Gain
    /// above ~2x therefore mostly amplifies noise, and does two specific
    /// kinds of damage: it clips real speech into distortion that ASR
    /// reads as `[BLANK_AUDIO]`, and it lifts the noise floor enough that
    /// webrtc-vad never sees an end-of-utterance, so segments run past
    /// `IDLE_ASR_MAX_SECS` and get dropped — silently disabling the
    /// ASR wake-phrase path. Check `data/debug_last_*.wav` peaks before
    /// changing this.
    pub mic_gain: f64,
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
    /// that opts out of this platform's offline guarantee. Selecting a cloud
    /// provider without both a key and a model falls back to local at
    /// runtime; see `llm::Backend::from_config`.
    ///
    /// One of `"local"`, `"openrouter"`, or `"groq"`.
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
    /// Groq API key. Never serialized, same as the OpenRouter one — only
    /// [`Self::groq_api_key_set`] / [`Self::groq_api_key_hint`] reach the
    /// browser. Kept separate from OpenRouter's so both can be configured at
    /// once and switching providers costs nothing.
    #[serde(skip_serializing)]
    pub groq_api_key: String,
    #[serde(default)]
    pub groq_api_key_set: bool,
    #[serde(default)]
    pub groq_api_key_hint: String,
    /// Groq model id, e.g. `"llama-3.3-70b-versatile"`. Only meaningful when
    /// [`Self::llm_backend`] is `"groq"`.
    pub groq_model: String,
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
    /// Sampling temperature for the offline LLM. Higher = more varied,
    /// lower = more repetitive but more predictable. Read fresh per turn.
    pub llm_temperature: f64,
    /// Nucleus-sampling cutoff for the offline LLM. Read fresh per turn.
    pub llm_top_p: f64,
    /// Initial sampling temperature for the offline speech-to-text engine.
    /// 0.0 is greedy decoding and the right default. Raising it makes whisper
    /// less likely to lock into a repetition loop on hard audio (the failure
    /// mode that makes a big model emit the same sentence three times), at the
    /// cost of transcribing more loosely. Read fresh on every transcription.
    ///
    /// This is whisper's *initial* temperature, not its fallback increment —
    /// the ladder stays disabled in `asr::transcribe_raw`, because retrying up
    /// to six full decodes is an unbounded latency spike mid-conversation.
    pub asr_temperature: f64,
    /// Seconds the RAG embedding model may sit unused before it is dropped
    /// from memory, to be reloaded on the next knowledge-base query. 0 keeps
    /// it resident forever once loaded.
    ///
    /// Lazy loading alone only kept plain conversation from paying for
    /// retrieval; one knowledge question pinned ~450MB for the life of the
    /// process. Reloading costs about a second, once, and only when a
    /// knowledge question follows a long gap.
    pub rag_idle_unload_seconds: i64,
    /// Share of the 7.4GB pool `/config`'s Memory tab treats as the ceiling.
    ///
    /// Not 100% on purpose: the last few hundred megabytes are not usable in
    /// practice on this board, because a GPU allocation that cannot be
    /// satisfied does not fail loudly — it silently drops the stage to the
    /// CPU, and TTS pays ~12x per sentence for that.
    pub memory_budget_percent: i64,
    /// A `.gguf` to load *instead of* the chat model when running deep
    /// extraction, which happens with every other model unloaded.
    ///
    /// Summaries, topics and entities come from the LLM — the embedding model
    /// only makes vectors — so extraction quality is normally capped by
    /// whatever chat model fits beside TTS, whisper and the wake word. With
    /// those gone there is room for something several times larger, and it
    /// only has to be resident for the length of the batch. Empty = reuse the
    /// chat model, making the feature a no-op rather than an error.
    pub extraction_llm_model_path: String,
    /// Blend between a chunk's text vector and its metadata vector during
    /// retrieval: `(1-w)*cos(q, text) + w*cos(q, metadata)`.
    ///
    /// `0.0` reproduces pre-0027 behaviour exactly (text only), which is what
    /// makes measuring the change honest. `1.0` is metadata-only. Chunks with
    /// no metadata vector always score on text alone regardless.
    pub rag_metadata_weight: f64,
    /// What is pasted into the prompt for each retrieved chunk: `"text"`
    /// (the chunk verbatim, ~1092 chars), `"summary"` (~256 chars), or
    /// `"both"`.
    ///
    /// The only place in retrieval where real end-to-end time is available —
    /// roughly 460 tokens, ~360ms of prefill, per chunk. It trades against
    /// the model's ability to quote exact figures, since on `"summary"` it
    /// never sees the source text.
    pub rag_context_mode: String,
    /// Below this many term-matched chunks, the metadata filter is discarded
    /// and the vector search runs over every chunk instead.
    ///
    /// The guarantee that makes the filter safe: an unusually phrased
    /// question falls through to exactly the pre-0027 search rather than
    /// retrieving a thin, arbitrary candidate set.
    pub rag_min_candidates: i64,
    /// Cosine floor for deciding a stored topic/entity is one the question is
    /// about.
    pub rag_term_match_threshold: f64,
    /// Hard cap on how many terms one question may match, so a query sitting
    /// near the centroid of the whole vocabulary cannot select the corpus.
    pub rag_term_match_top_n: i64,
    /// Whether uploads defer metadata extraction to that separate pass.
    ///
    /// Off: uploads extract inline with the chat model, as before. On: an
    /// upload stores chunks and embeddings only — searchable immediately, but
    /// without summaries until deep extraction is run.
    pub deep_extraction_enabled: bool,
    /// One-line summary of the most recent deep-extraction pass, e.g.
    /// "2 document(s), 37 chunk(s), 184s". Written by the `--extract-only`
    /// process, which has no web server of its own to report through, and read
    /// by `/config` after the restart.
    pub last_extraction_report: String,
    /// Hard cap on reply length for **typed** chat, where a longer on-screen
    /// answer costs nothing but time to read. See
    /// [`Self::llm_voice_max_tokens`] for the spoken path, which is capped
    /// much lower on purpose.
    pub llm_max_tokens: i64,
    /// Hard cap on reply length for **spoken** replies. Deliberately well
    /// below [`Self::llm_max_tokens`]: at ~20-30 tokens/sec on this board a
    /// 512-token answer is 15-25s of generation before TTS even starts, and
    /// a spoken answer that long is a genuinely long wait. Only shortens the
    /// worst case — normal short answers stop well before either cap.
    pub llm_voice_max_tokens: i64,
    /// llama.cpp context window. Bigger fits more conversation history and
    /// retrieved document text, but the KV cache grows with it, and on this
    /// board's shared 7.4GB pool that memory comes straight out of what the
    /// other engines can use. **Restart-only** — fixed when the model loads.
    pub llm_n_ctx: i64,
    /// Diffusion denoising steps for TTS synthesis. A real quality/speed
    /// tradeoff: fewer steps measurably changes how the audio *sounds*, not
    /// just how long it takes. Listen before lowering it.
    pub tts_steps: i64,
    /// Diffusion steps for the **first** chunk of a reply only.
    ///
    /// Synthesis cost is dominated by these steps (the vector estimator runs
    /// once per step, sequentially). The first chunk is the one the user is
    /// actually waiting on — every later chunk is synthesized while the
    /// previous one plays, so its cost is hidden. Lowering this alone buys
    /// back time-to-first-audio while leaving the bulk of the reply at full
    /// quality.
    pub tts_first_chunk_steps: i64,
    /// Speech rate multiplier (>1.0 = faster). Unlike [`Self::tts_steps`]
    /// this only affects pacing, not the character of the voice, so it's a
    /// comparatively safe lever for "don't make me wait as long".
    pub tts_speed: f64,
    /// Compute device for the wake-word detector. **Defaults to `"cpu"`**,
    /// unlike every other stage.
    ///
    /// Its three models total ~2.7MB, far too small to benefit from the GPU,
    /// while the CUDA execution provider lazily creates cuBLAS and cuDNN
    /// handles that reserve much more memory than the models do. Under the
    /// memory pressure of a loaded LLM + TTS that reservation failed with
    /// `CUDNN failure 4000` and took the entire hands-free loop with it.
    /// Restart-only, like the other device settings.
    pub wakeword_device: String,
    /// Compute device for the RAG embedding model. Restart-only — like the
    /// other `*_device` fields, this is read once at startup when
    /// `SharedEmbeddingEngine` is constructed; the model itself still loads
    /// lazily on first knowledge-base use (see `rag::SharedEmbeddingEngine`).
    /// GPU falls back to CPU on its own if CUDA is unavailable.
    pub rag_device: String,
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
    /// How much continuous silence (ms) must follow speech before the robot
    /// decides the utterance is over.
    ///
    /// This is dead air on **every** turn — transcription, retrieval and
    /// generation all wait on it — so it sets the floor on how fast the robot
    /// can possibly reply. Default 350ms, down from a previously hardcoded
    /// 600ms. Raise it if the robot cuts you off when you pause mid-sentence;
    /// lower it if replies feel laggy. Read fresh each turn, so changes take
    /// effect without a restart.
    pub vad_trailing_silence_ms: i64,
    /// Minimum accumulated speech (ms) before trailing silence is allowed to
    /// end an utterance — what stops a cough or a door from being treated as
    /// a question. Only meaningful alongside
    /// [`Self::vad_trailing_silence_ms`].
    pub vad_min_speech_ms: i64,
    /// What the robot says the instant it wakes, before it has heard the
    /// question. Synthesized once per voice and cached (see
    /// `orchestrator::play_ack`), so changing this takes effect on the next
    /// wake, not immediately.
    pub ack_phrase: String,
    /// Play a short filler while the knowledge base is searched and the prompt
    /// is prefilled.
    ///
    /// It does not make the answer arrive sooner — it fills the silence so the
    /// gap stops *feeling* like waiting, which is what turn-taking comfort
    /// actually depends on. Deliberately limited to knowledge-base turns: on a
    /// fast reply there is no gap to cover and it would just be a verbal tic.
    pub backchannel_enabled: bool,
    /// What that filler says, when only one phrase is configured. Superseded
    /// by [`Self::backchannel_phrases`] and kept only so a deployment that
    /// customized this before migration 0023 doesn't silently revert to the
    /// stock list; [`Self::backchannel_variants`] resolves the two.
    pub backchannel_phrase: String,
    /// Newline-separated filler phrases, chosen from at random per turn. One
    /// phrase repeated every time is a verbal tic — the thing migration 0022
    /// set out to avoid — so variety is what keeps it sounding like thinking
    /// rather than a stuck recording. Synthesized once *per phrase* and
    /// cached, so the variety costs one extra synthesis per distinct phrase
    /// and nothing thereafter.
    pub backchannel_phrases: String,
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

/// Resolves the newline-separated filler list against the pre-0023 singular
/// phrase.
///
/// Blank lines are dropped and each line trimmed, so the `/config` textarea
/// can be edited casually (trailing newline, stray indentation) without
/// producing an empty phrase that would synthesize to silence. Falls back to
/// `singular` when the list is empty, which is what preserves a phrase
/// customized before the list existed.
///
/// A free function rather than only a method so it can be tested without
/// constructing a whole [`AppConfig`] — the struct deliberately has no
/// `Default`, since an all-empty config is not a meaningful state and
/// deriving one would let a missing field silently pass as valid.
pub fn filler_variants<'a>(phrases: &'a str, singular: &'a str) -> Vec<&'a str> {
    let listed: Vec<&str> = phrases
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if !listed.is_empty() {
        return listed;
    }
    let single = singular.trim();
    if single.is_empty() {
        Vec::new()
    } else {
        vec![single]
    }
}

impl AppConfig {
    /// The filler phrases to choose from. See [`filler_variants`].
    pub fn backchannel_variants(&self) -> Vec<&str> {
        filler_variants(&self.backchannel_phrases, &self.backchannel_phrase)
    }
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
    pub rag_chunk_words: Option<i64>,
    pub rag_chunk_overlap_words: Option<i64>,
    pub speaker_volume: Option<f64>,
    pub mic_gain: Option<f64>,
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
    pub rag_device: Option<String>,
    pub wakeword_device: Option<String>,
    pub llm_temperature: Option<f64>,
    pub llm_top_p: Option<f64>,
    pub llm_max_tokens: Option<i64>,
    pub llm_voice_max_tokens: Option<i64>,
    pub llm_n_ctx: Option<i64>,
    pub tts_steps: Option<i64>,
    pub tts_first_chunk_steps: Option<i64>,
    pub tts_speed: Option<f64>,
    /// A new API key to store. An **empty string means "leave the stored key
    /// alone"**, so saving the config form without retyping the secret does
    /// not wipe it. Use [`Self::clear_openrouter_api_key`] to actually remove it.
    pub openrouter_api_key: Option<String>,
    /// Explicitly delete the stored API key. Separate from
    /// [`Self::openrouter_api_key`] precisely so that "I didn't retype it" and
    /// "I want it gone" can't be confused for one another.
    pub clear_openrouter_api_key: Option<bool>,
    pub groq_api_key: Option<String>,
    pub clear_groq_api_key: Option<bool>,
    pub groq_model: Option<String>,
    pub conversation_memory_turns: Option<i64>,
    pub conversation_resume_minutes: Option<i64>,
    pub extraction_prompt: Option<String>,
    pub vad_mode: Option<String>,
    pub vad_trailing_silence_ms: Option<i64>,
    pub vad_min_speech_ms: Option<i64>,
    pub ack_phrase: Option<String>,
    pub backchannel_enabled: Option<bool>,
    pub backchannel_phrase: Option<String>,
    pub backchannel_phrases: Option<String>,
    pub asr_temperature: Option<f64>,
    pub rag_idle_unload_seconds: Option<i64>,
    pub memory_budget_percent: Option<i64>,
    pub extraction_llm_model_path: Option<String>,
    pub rag_metadata_weight: Option<f64>,
    pub rag_context_mode: Option<String>,
    pub rag_min_candidates: Option<i64>,
    pub rag_term_match_threshold: Option<f64>,
    pub rag_term_match_top_n: Option<i64>,
    pub deep_extraction_enabled: Option<bool>,
    pub last_extraction_report: Option<String>,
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
1-2 sentences. Write \"summary\", \"topics\" and \"keywords\" in the SAME LANGUAGE as the input \
text; leave \"entities\" exactly as they appear. If the text contains none of something, use an \
empty list.";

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
    /// LLM-written summary, for the `summary`/`both` prompt context modes.
    pub summary: String,
    /// Normalized topic + entity strings this chunk holds, for the metadata
    /// filter's posting list. Parsed from the stored JSON at load time so the
    /// chunk row stays the single source of truth for term membership.
    pub terms: Vec<String>,
    /// Vector over summary+topics+entities. `None` for a chunk whose metadata
    /// has not been extracted, which then scores on its text vector alone.
    pub metadata_embedding: Option<Vec<f32>>,
}

/// One distinct topic/entity string in the corpus, with its embedding —
/// the vocabulary the metadata filter ranks a question against.
#[derive(Debug, Clone)]
pub struct TermVector {
    pub term: String,
    pub embedding: Vec<f32>,
}

/// Lowercases, trims and collapses whitespace so the same concept written
/// two ways lands on one term.
///
/// Deliberately conservative: it does not stem or split on punctuation
/// inside a term, because the vocabulary here is dominated by proper nouns
/// ("Pondok Modern Tazakka", "Anang Rikza Masyhadi") where an aggressive
/// normalizer would merge genuinely different entities.
pub fn normalize_term(raw: &str) -> String {
    /// Longest string still plausibly a topic or named entity.
    ///
    /// Extraction sometimes returns a whole sentence as an "entity" — a real
    /// example from this corpus ran 105 characters: *"tazakka! jawaban:
    /// mumtaz! ... oke, pertanyaan terakhir"*. Such a term matches nothing
    /// useful, dilutes IDF, and costs an embedding, so it is rejected here
    /// rather than polluting the vocabulary. Generous enough for real
    /// entities: "Pondok Modern Tazakka" is 21 characters.
    const MAX_TERM_CHARS: usize = 64;

    let cleaned = raw.trim();
    if cleaned.chars().count() > MAX_TERM_CHARS {
        return String::new();
    }
    cleaned
        .trim_matches(|c: char| c.is_ascii_punctuation())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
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

    #[test]
    fn normalize_term_folds_case_and_whitespace() {
        assert_eq!(normalize_term("  Pondok   Modern  Tazakka "), "pondok modern tazakka");
        assert_eq!(normalize_term("Leadership."), "leadership");
        assert_eq!(normalize_term(""), "");
    }

    /// Deliberately conservative: this vocabulary is mostly proper nouns, and
    /// an aggressive normalizer would merge genuinely different entities.
    /// Extraction occasionally returns a whole sentence as an "entity".
    /// Those must not enter the vocabulary: they match nothing, dilute IDF,
    /// and cost an embedding each.
    #[test]
    fn normalize_term_rejects_sentence_length_junk() {
        let junk = "tazakka! jawaban: mumtaz! tazakka! jawaban: perekut umat, \
                    yes we can! dua puluh. oke, pertanyaan terakhir";
        assert_eq!(normalize_term(junk), "", "a 105-char 'entity' must be dropped");
        // Real entities are well inside the bound.
        assert_eq!(normalize_term("Pondok Modern Tazakka"), "pondok modern tazakka");
    }

    #[test]
    fn normalize_term_keeps_distinct_entities_distinct() {
        assert_ne!(normalize_term("Anang Rikza Masyhadi"), normalize_term("Anizar Masyhadi"));
        assert_ne!(normalize_term("Pondok Modern Tazakka"), normalize_term("Pesantren Al-Fatih"));
        // Internal punctuation is preserved — only the edges are trimmed.
        assert_eq!(normalize_term("Al-Fatih"), "al-fatih");
    }

    #[test]
    fn filler_list_is_split_per_line() {
        assert_eq!(
            filler_variants("Baiklah\nSebentar\nOke sebentar", "ignored"),
            ["Baiklah", "Sebentar", "Oke sebentar"]
        );
    }

    #[test]
    fn filler_list_drops_blank_lines_and_trims() {
        // A textarea edited by hand grows stray blank lines and indentation;
        // an empty phrase would synthesize to silence rather than error.
        assert_eq!(
            filler_variants("  Baiklah  \n\n\n   \nSebentar\n", "ignored"),
            ["Baiklah", "Sebentar"]
        );
    }

    /// The compatibility path: a deployment that customized the single
    /// `backchannel_phrase` before migration 0023 must keep hearing its own
    /// wording, not silently revert to the stock list.
    #[test]
    fn filler_falls_back_to_the_pre_0023_single_phrase() {
        assert_eq!(filler_variants("", "Tunggu sebentar ya"), ["Tunggu sebentar ya"]);
    }

    #[test]
    fn filler_falls_back_when_the_list_is_only_whitespace() {
        assert_eq!(filler_variants("   \n\n  ", "Sebentar"), ["Sebentar"]);
    }

    /// Both empty means the feature is off — `play_backchannel` returns early
    /// rather than synthesizing an empty string.
    #[test]
    fn filler_is_empty_when_nothing_is_configured() {
        assert!(filler_variants("", "   ").is_empty());
    }

    #[test]
    fn filler_list_wins_over_the_single_phrase() {
        assert_eq!(filler_variants("Baiklah", "Sebentar ya"), ["Baiklah"]);
    }
}
