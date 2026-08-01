//! The hands-free interaction loop: wake → ack → listen → transcribe →
//! route → generate → speak, per `architecture.md` §3. One long-lived async
//! task driven by `tokio::select!` over mic frames and timers — see
//! [`run`].
//!
//! The state machine itself ([`run_with`]) is generic over [`FrameSource`]
//! (where mic frames come from) and [`PlaybackSink`] (where synthesized
//! audio goes), so the exact same logic drives both the physical
//! `cpal`-backed hands-free loop ([`run`]) and a browser session over
//! `/ws/voice` (see the `api` crate) — per `ui_architecture.md` §2.3, the
//! browser page is a second client onto the same backend, not a separate
//! reimplementation.

mod wake_phrase;

pub use wake_phrase::{match_wake_phrase, WakeMatch};

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use audio::{MicStream, PlaybackQueue};
use db::{Db, MessageRole};
use llm::{ChatMessage, GenerationConfig, LlmEngine};
use tts::{SentenceChunker, SharedTtsEngine, Style};
use vad::{f32_to_i16_frame, SegmentEvent, UtteranceSegmenter, VadMode};
use wakeword::{normalize_to_pcm16, WakeDebouncer, WakewordEngine};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    IdleListening,
    Ack,
    Listening,
    Transcribing,
    Routing,
    Generating,
    Speaking,
}

/// How many times in a row `Transcribing` may come back with nothing but a
/// noise/hallucination tag before the robot gives up and goes back to
/// `IdleListening`. VAD segments plenty of non-speech (a click, a breath, a
/// cough) as an "utterance" worth transcribing; without a retry budget the
/// first one of those after a wake ended the whole interaction, which meant
/// the user had to say the wake word again just to ask their question.
const MAX_NOISE_RETRIES: u32 = 2;

/// Response length cap for the voice/hands-free pipeline specifically —
/// well below `llm::GenerationConfig::default()`'s 512, which is shared
/// with text chat where longer on-screen answers are fine. A spoken answer
/// that long is a genuinely long wait; this only shortens the worst case
/// (a verbose answer), since normal short answers already stop at EOS well
/// before either cap.
///
/// Lowered from 200: a real reported wait ("finishing playback..." to
/// "finished speaking" 33 seconds apart) traced back to a response that ran
/// most of the way to the 200-token cap — not a bug, genuinely that much
/// synthesized audio queued up. `system_prompt` already asks the model for
/// "1 to 3 sentences unless more detail is asked for", but a hard cap is the
/// only *guaranteed* bound when it doesn't stop on its own. 120 tokens is
/// still generous for that (roughly 90 words) while keeping the worst case
/// well under a minute of Indonesian speech.
const VOICE_MAX_TOKENS: i32 = 120;

#[derive(Debug, thiserror::Error)]
pub enum OrchestratorError {
    #[error("audio error: {0}")]
    Audio(#[from] audio::AudioError),
    #[error("vad error: {0}")]
    Vad(#[from] vad::VadError),
    #[error("wakeword error: {0}")]
    Wakeword(#[from] wakeword::WakewordError),
    #[error("asr error: {0}")]
    Asr(#[from] asr::AsrError),
    #[error("llm error: {0}")]
    Llm(#[from] llm::LlmError),
    #[error("tts error: {0}")]
    Tts(#[from] tts::TtsError),
    #[error("database error: {0}")]
    Db(#[from] db::DbError),
    #[error("mic stream ended unexpectedly")]
    MicStreamClosed,
    #[error("voice session ended")]
    SessionClosed,
}

/// A source of mic frames — normalized `[-1.0, 1.0]` f32 PCM at
/// [`vad::SAMPLE_RATE`], any fixed frame size the caller chose at
/// construction. Implemented by [`audio::MicStream`] (physical `cpal` mic)
/// and, in the `api` crate, by a WebSocket-fed equivalent.
pub trait FrameSource: Send {
    fn recv(&mut self) -> impl Future<Output = Option<Vec<f32>>> + Send;
    /// Mutes/unmutes capture (see [`audio::MicStream::set_muted`]). Default
    /// no-op: the browser `/ws/voice` source has no physical echo path of
    /// its own (mic and speaker are separate `getUserMedia`/`<audio>`
    /// pipelines with the browser's own echo cancellation), so only the
    /// physical `cpal` source needs to actually implement this.
    fn set_muted(&self, _muted: bool) {}
}

impl FrameSource for MicStream {
    async fn recv(&mut self) -> Option<Vec<f32>> {
        MicStream::recv(self).await
    }
    fn set_muted(&self, muted: bool) {
        MicStream::set_muted(self, muted);
    }
}

/// A sink for synthesized audio — implemented by [`audio::PlaybackQueue`]
/// (physical `cpal` speaker) and, in the `api` crate, by a WebSocket-fed
/// equivalent that streams chunks to the browser instead of a speaker.
pub trait PlaybackSink: Send + Sync {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), OrchestratorError>;
    /// Sets playback gain (1.0 = unchanged). Default no-op: the browser
    /// `/ws/voice` sink has no physical speaker of its own — the client
    /// controls its own `<audio>` element volume — so only the physical
    /// `cpal` sink needs to actually implement this.
    fn set_volume(&self, _volume: f32) {}
    /// True once everything enqueued has actually finished playing. Default
    /// `true` (nothing to wait for): the browser sink streams chunks to the
    /// client over the WS connection and has no local buffer of its own to
    /// drain, so callers gate on their own duration estimate for that sink
    /// same as before — only the physical `cpal` sink can answer this
    /// precisely (see `audio::PlaybackQueue::is_drained`).
    fn is_drained(&self) -> bool {
        true
    }
}

impl PlaybackSink for PlaybackQueue {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), OrchestratorError> {
        PlaybackQueue::enqueue(self, samples, sample_rate).map_err(OrchestratorError::from)
    }
    fn set_volume(&self, volume: f32) {
        PlaybackQueue::set_volume(self, volume);
    }
    fn is_drained(&self) -> bool {
        PlaybackQueue::is_drained(self)
    }
}

/// Lets the one physical speaker be shared as a [`PlaybackSink`] across
/// several independent callers at once — the physical wake-word loop
/// ([`run`]) and any number of `/ptt` phone-mic sessions all want their
/// replies to come out of the same USB speaker, but there can only be one
/// underlying `cpal` output stream/[`PlaybackQueue`] for that device.
/// `PlaybackQueue`'s own methods already take `&self` (its queue/volume are
/// internally synchronized), so this just delegates through the `Arc`.
impl PlaybackSink for std::sync::Arc<PlaybackQueue> {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), OrchestratorError> {
        PlaybackQueue::enqueue(self, samples, sample_rate).map_err(OrchestratorError::from)
    }
    fn set_volume(&self, volume: f32) {
        PlaybackQueue::set_volume(self, volume);
    }
    fn is_drained(&self) -> bool {
        PlaybackQueue::is_drained(self)
    }
}

#[derive(Clone)]
pub struct WakewordPaths {
    pub melspectrogram: std::path::PathBuf,
    pub embedding: std::path::PathBuf,
    pub classifier: std::path::PathBuf,
}

pub struct OrchestratorDeps {
    pub db: Db,
    pub llm: Arc<LlmEngine>,
    pub asr: Arc<asr::AsrEngine>,
    pub tts: Arc<SharedTtsEngine>,
    pub voice_styles: Arc<HashMap<String, Arc<Style>>>,
    pub embedder: Arc<rag::SharedEmbeddingEngine>,
    pub rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    pub wakeword_paths: WakewordPaths,
    /// Number of consecutive above-threshold wakeword chunks required before
    /// firing a wake event (architecture.md §4: "require threshold for 2
    /// consecutive frames").
    pub wake_debounce_frames: u32,
    pub trailing_silence_ms: u32,
    pub min_speech_ms: u32,
    pub status_tx: Option<tokio::sync::broadcast::Sender<State>>,
    /// Filtered ASR transcript of each utterance, forwarded as soon as it's
    /// available (before generation starts) — used by the browser `/voice`
    /// session to show "what was heard" live. `None` for the physical
    /// hands-free loop, which has nowhere to display it.
    pub transcript_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    /// Raw LLM token pieces as they're generated, streamed alongside TTS
    /// synthesis — lets the browser `/voice` session show a live text
    /// transcript of what Fatih is saying, not just play the audio. `None`
    /// for the physical hands-free loop, which has nowhere to display it.
    pub response_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
}

/// Runs the hands-free loop against the physical `cpal` mic and the shared
/// physical speaker, forever (or until a fatal I/O error). Intended for the
/// server's background hands-free task — see [`run_with`] for the
/// browser-session equivalent.
///
/// `playback` is passed in (not opened here) because it's shared with any
/// `/ptt` phone-mic sessions too — there is exactly one physical speaker, so
/// exactly one `PlaybackQueue`/`cpal` output stream may own it; opening a
/// second one for the same device would either fail outright or fight the
/// first for the hardware.
pub async fn run(
    deps: OrchestratorDeps,
    devices: audio::DeviceSelection,
    playback: std::sync::Arc<PlaybackQueue>,
) -> Result<(), OrchestratorError> {
    let mic = MicStream::start_with(vad::FRAME_SAMPLES, &devices)?;
    run_with(deps, mic, playback).await
}

/// The state machine itself, generic over where frames come from and where
/// synthesized audio goes — see the module docs.
pub async fn run_with<S: FrameSource, P: PlaybackSink>(
    deps: OrchestratorDeps,
    mut mic: S,
    playback: P,
) -> Result<(), OrchestratorError> {
    let mut wakeword_engine = WakewordEngine::load(
        &deps.wakeword_paths.melspectrogram,
        &deps.wakeword_paths.embedding,
        &deps.wakeword_paths.classifier,
    )?;

    let mut state = State::IdleListening;
    emit_state(&deps, state);

    // Scratch data carried between loop iterations as plain locals (NOT
    // thread-locals: this task can be resumed on a different OS thread after
    // any `.await` under tokio's work-stealing scheduler, so thread-local
    // storage would silently lose data written before the previous await).
    let mut pending_utterance: Option<Vec<i16>> = None;
    let mut pending_user_text: Option<(String, String)> = None;
    let mut pending_rag_context: rag::RagContext = rag::RagContext::default();
    let mut conversation_id: Option<String> = None;
    // A question the user said in the same breath as the wake word ("fatih,
    // who is Ada?") — lets `Ack` skip the listen step entirely.
    let mut pending_question: Option<String> = None;
    // Synthesized ack audio, cached across wakes (keyed by voice id + ack
    // phrase, so a change to either via /config still takes effect).
    // Re-synthesizing the ack phrase on every single wake added most of a
    // second of dead air before the robot answered.
    let mut ack_cache: Option<(String, String, Vec<f32>)> = None;
    // How many times in a row `Transcribing` has come back with nothing but
    // a noise/hallucination tag ("[BLANK_AUDIO]", "[CLICK]", ...) for the
    // *current* wake. VAD segments plenty of non-speech (a click, a breath,
    // a cough) as an "utterance" worth transcribing; whisper correctly
    // tags those as noise, but giving up on the whole interaction the first
    // time that happens made the robot bail after every stray sound instead
    // of waiting for the actual question. Reset to 0 on every fresh wake.
    let mut noise_retries: u32 = 0;

    loop {
        state = match state {
            State::IdleListening => {
                let config = deps.db.get_config().await?;
                playback.set_volume(config.speaker_volume as f32);
                match wait_for_wake(
                    &mut mic,
                    &mut wakeword_engine,
                    config.wake_threshold as f32,
                    deps.wake_debounce_frames,
                    parse_vad_mode(&config.vad_mode),
                    &config.vocabulary_hints,
                    &deps,
                )
                .await?
                {
                    WakeSignal::WakeWord => pending_question = None,
                    WakeSignal::SpokenPhrase { remainder } => {
                        pending_question = Some(remainder).filter(|r| !r.trim().is_empty());
                    }
                }
                State::Ack
            }
            State::Ack => {
                tracing::info!("wake detected — replying with ack phrase");
                play_ack(&deps, &mic, &playback, &mut ack_cache).await?;
                match pending_question.take() {
                    // The wake word and the question arrived together, so
                    // there's nothing left to listen for — go straight to
                    // answering rather than making the user repeat it.
                    Some(question) => {
                        tracing::info!(heard = %question, "question came with the wake word");
                        if let Some(tx) = &deps.transcript_tx {
                            let _ = tx.send(question.clone());
                        }
                        pending_user_text = Some((question.clone(), question));
                        State::Routing
                    }
                    None => {
                        tracing::info!("listening for your question...");
                        noise_retries = 0;
                        State::Listening
                    }
                }
            }
            State::Listening => {
                let config = deps.db.get_config().await?;
                let idle_timeout = Duration::from_secs(config.idle_timeout_seconds.max(1) as u64);
                match listen_for_utterance(
                    &mut mic,
                    idle_timeout,
                    deps.trailing_silence_ms,
                    deps.min_speech_ms,
                    parse_vad_mode(&config.vad_mode),
                )
                .await?
                {
                    Some(pcm16) => {
                        tracing::info!(
                            duration_secs = pcm16.len() as f32 / vad::SAMPLE_RATE as f32,
                            "captured audio, transcribing..."
                        );
                        pending_utterance = Some(pcm16);
                        State::Transcribing
                    }
                    None => {
                        tracing::info!("no speech heard before idle timeout, going back to sleep");
                        play_idle_earcon(&mic, &playback).await?;
                        State::IdleListening
                    }
                }
            }
            State::Transcribing => {
                let pcm16 = pending_utterance.take().unwrap_or_default();
                let samples_f32 = i16_to_f32_normalized(&pcm16);
                // Nobody reads the mic while ASR runs (a few hundred ms),
                // but `MicStream`'s channel is unbounded, so frames captured
                // during that gap would otherwise pile up unconsumed and
                // then get drained all at once — not in real time — the
                // next time something does read the mic. When that next
                // reader was `wait_for_wake`, this stale backlog (often
                // still containing the tail of whatever was just judged
                // noise) could cross the wake debounce threshold in a
                // handful of milliseconds, immediately re-triggering a wake
                // that no one actually said. Muting here drops those frames
                // at the source instead of letting them queue up.
                let config = deps.db.get_config().await?;
                mic.set_muted(true);
                let transcription = deps
                    .asr
                    .transcribe(samples_f32, &config.vocabulary_hints)
                    .await?;
                mic.set_muted(false);
                match transcription.filtered {
                    Some(text) if !text.trim().is_empty() => {
                        tracing::info!(heard = %text, "transcribed");
                        if let Some(tx) = &deps.transcript_tx {
                            let _ = tx.send(text.clone());
                        }
                        pending_user_text = Some((text, transcription.raw));
                        State::Routing
                    }
                    _ => {
                        if noise_retries < MAX_NOISE_RETRIES {
                            noise_retries += 1;
                            tracing::info!(
                                raw = %transcription.raw,
                                attempt = noise_retries,
                                "heard only noise/silence, still listening for your question..."
                            );
                            State::Listening
                        } else {
                            tracing::info!(
                                raw = %transcription.raw,
                                "transcription was empty/noise after filtering, going back to sleep"
                            );
                            State::IdleListening
                        }
                    }
                }
            }
            State::Routing => {
                let user_text = pending_user_text
                    .as_ref()
                    .map(|(t, _)| t.as_str())
                    .unwrap_or_default();
                tracing::info!("checking knowledge base for relevant context...");
                let config = deps.db.get_config().await?;
                let index_guard = deps.rag_index.read().await;
                pending_rag_context = rag::build_context(
                    &deps.embedder,
                    &index_guard,
                    config.rag_document_similarity_threshold as f32,
                    config.rag_chunk_top_k as usize,
                    user_text,
                )
                .await;
                drop(index_guard);
                if pending_rag_context.used_rag() {
                    tracing::info!(
                        chunks = pending_rag_context.sources.len(),
                        "found relevant document context"
                    );
                } else {
                    tracing::info!("no relevant documents found; answering from general knowledge");
                }
                State::Generating
            }
            State::Generating => {
                let (user_text, raw_asr_text) = pending_user_text.take().unwrap_or_default();

                let rag_context = std::mem::take(&mut pending_rag_context);
                let conv_id = get_or_create_conversation(&deps.db, &mut conversation_id).await?;
                // Capped well below `GenerationConfig::default()`'s 512 —
                // that default is shared with text chat, where a longer
                // on-screen answer is fine, but a *spoken* answer this long
                // is a genuinely long wait even before TTS: at maybe 20-30
                // tokens/sec on this board, 512 tokens is 15-25+ seconds of
                // generation alone. Voice answers should be concise anyway;
                // this only shortens the worst case (verbose answers), not
                // normal short ones, which already stop well before either
                // cap.
                let gen_config = GenerationConfig {
                    max_tokens: VOICE_MAX_TOKENS,
                    ..GenerationConfig::default()
                };
                let chat_messages = build_chat_messages(
                    &deps.db,
                    &deps.llm,
                    &conv_id,
                    &user_text,
                    &rag_context,
                    gen_config.max_tokens,
                )
                .await?;
                tracing::info!("thinking... (generating response)");
                deps.db
                    .create_message(
                        &conv_id,
                        MessageRole::User,
                        user_text,
                        Some(raw_asr_text),
                        rag_context.used_rag(),
                    )
                    .await?;

                let rx = deps.llm.generate_chat_stream(&chat_messages, gen_config)?;

                let config = deps.db.get_config().await?;
                let style = deps.voice_styles.get(&config.tts_voice).cloned();

                // Muted for the whole thinking+speaking phase, not just
                // while audio is actually playing — there's no AEC on this
                // board, so an open mic here picks up Fatih's own voice
                // (and its room echo/tail) as if it were the user, which is
                // exactly what was producing nonsense-language transcripts.
                // Unmuted unconditionally before the `?`, so an error mid
                // speech (e.g. a TTS failure) can never leave the mic
                // permanently deaf.
                mic.set_muted(true);
                let outcome = speak_response(
                    &playback,
                    &deps.tts,
                    style.as_ref(),
                    rx,
                    &deps.db,
                    &conv_id,
                    &rag_context.sources,
                    &deps,
                )
                .await;
                mic.set_muted(false);
                outcome?;

                State::IdleListening
            }
            State::Speaking => unreachable!("Speaking is handled inline within Generating"),
        };
        emit_state(&deps, state);
    }
}

/// Runs one push-to-talk turn: a client (the `/ptt` phone-mic page) has
/// already delimited the whole utterance itself by holding then releasing
/// its button, so unlike [`run_with`] this skips `wait_for_wake` and
/// `listen_for_utterance` entirely — there's no wake word to detect and no
/// VAD silence-timeout to find the end of speech, both of which push-to-talk
/// makes redundant by construction. Goes straight to
/// Transcribing → Routing → Generating → Speaking, reusing the exact same
/// RAG/response-cap/TTS-chunking pipeline `run_with`'s `Generating` arm uses,
/// so behavior (and config) stays identical between "say fatih" and "hold
/// the button" — just the trigger differs.
///
/// No ack phrase either: the button press *is* the acknowledgement (the UI
/// shows "recording" immediately), so skipping it removes a full TTS
/// round-trip of latency that only exists to cover for the fact that a
/// spoken wake word gives no other feedback.
pub async fn handle_ptt_turn<P: PlaybackSink>(
    deps: &OrchestratorDeps,
    playback: &P,
    pcm16: Vec<i16>,
    conversation_id: &mut Option<String>,
) -> Result<(), OrchestratorError> {
    emit_state(deps, State::Transcribing);
    let config = deps.db.get_config().await?;
    // `run_with`'s `IdleListening` arm is what normally applies this on the
    // wake-word path — that state is never entered here (there's no wake
    // loop running on this path at all), so without this the saved
    // `speaker_volume` would silently never reach the speaker for
    // push-to-talk turns.
    playback.set_volume(config.speaker_volume as f32);
    tracing::debug!(volume = config.speaker_volume, "applied speaker_volume for push-to-talk turn");
    let samples_f32 = i16_to_f32_normalized(&pcm16);
    let transcription = deps
        .asr
        .transcribe(samples_f32, &config.vocabulary_hints)
        .await?;

    let Some(user_text) = transcription.filtered.filter(|t| !t.trim().is_empty()) else {
        tracing::info!(
            raw = %transcription.raw,
            "push-to-talk utterance was empty/noise after filtering"
        );
        emit_state(deps, State::IdleListening);
        return Ok(());
    };
    tracing::info!(heard = %user_text, "transcribed (push-to-talk)");
    if let Some(tx) = &deps.transcript_tx {
        let _ = tx.send(user_text.clone());
    }

    emit_state(deps, State::Routing);
    tracing::info!("checking knowledge base for relevant context...");
    let index_guard = deps.rag_index.read().await;
    let rag_context = rag::build_context(
        &deps.embedder,
        &index_guard,
        config.rag_document_similarity_threshold as f32,
        config.rag_chunk_top_k as usize,
        &user_text,
    )
    .await;
    drop(index_guard);
    if rag_context.used_rag() {
        tracing::info!(
            chunks = rag_context.sources.len(),
            "found relevant document context"
        );
    } else {
        tracing::info!("no relevant documents found; answering from general knowledge");
    }

    emit_state(deps, State::Generating);
    let conv_id = get_or_create_conversation(&deps.db, conversation_id).await?;
    let gen_config = GenerationConfig {
        max_tokens: VOICE_MAX_TOKENS,
        ..GenerationConfig::default()
    };
    let chat_messages = build_chat_messages(
        &deps.db,
        &deps.llm,
        &conv_id,
        &user_text,
        &rag_context,
        gen_config.max_tokens,
    )
    .await?;
    deps.db
        .create_message(
            &conv_id,
            MessageRole::User,
            user_text.clone(),
            Some(transcription.raw),
            rag_context.used_rag(),
        )
        .await?;

    let rx = deps.llm.generate_chat_stream(&chat_messages, gen_config)?;
    let style = deps.voice_styles.get(&config.tts_voice).cloned();
    speak_response(
        playback,
        &deps.tts,
        style.as_ref(),
        rx,
        &deps.db,
        &conv_id,
        &rag_context.sources,
        deps,
    )
    .await?;

    emit_state(deps, State::IdleListening);
    Ok(())
}

fn emit_state(deps: &OrchestratorDeps, state: State) {
    tracing::debug!(?state, "orchestrator state transition");
    if let Some(tx) = &deps.status_tx {
        let _ = tx.send(state);
    }
}

/// How the robot was woken.
enum WakeSignal {
    /// The ONNX wake-word head fired — sub-100ms, no transcription needed.
    WakeWord,
    /// A captured utterance transcribed to something matching the wake
    /// phrase. `remainder` is anything said after it in the same breath.
    SpokenPhrase { remainder: String },
}

/// Utterances outside this range are never worth transcribing while idle:
/// shorter is a cough or a door, longer is a conversation happening nearby,
/// and neither is someone addressing the robot.
const IDLE_ASR_MIN_SECS: f32 = 0.25;
const IDLE_ASR_MAX_SECS: f32 = 12.0;

/// Maps `AppConfig.vad_mode` to a `webrtc-vad` mode, defaulting to `Quality`
/// (least aggressive/most sensitive) for anything unset or unrecognized —
/// the safe choice, since the aggressive modes can silently stop detecting
/// speech at all on a mic that isn't right next to your mouth (see
/// `listen_for_utterance`'s doc comment).
fn parse_vad_mode(s: &str) -> VadMode {
    match s.trim().to_lowercase().as_str() {
        "low_bitrate" | "low-bitrate" => VadMode::LowBitrate,
        "aggressive" => VadMode::Aggressive,
        "very_aggressive" | "very-aggressive" => VadMode::VeryAggressive,
        _ => VadMode::Quality,
    }
}

/// Waits for either wake path to trigger.
///
/// Two detectors run over the same frames:
///
/// 1. The ONNX wake-word head — instant, but trained only on synthesized
///    speech, so it misses plenty of real voices and pronunciations.
/// 2. VAD segmentation + ASR + fuzzy phrase match — costs a transcription
///    per utterance, but recognizes "fatih", "hello fatih", "fatik",
///    "fateh" and friends regardless of whose voice it is.
///
/// Path 2 exists because path 1 alone left the robot simply not responding
/// for users whose pronunciation the synthetic training set never covered —
/// no error, no feedback, just silence. Path 1 is kept because when it does
/// fire it is far faster and cheaper than transcribing.
async fn wait_for_wake<S: FrameSource>(
    mic: &mut S,
    engine: &mut WakewordEngine,
    threshold: f32,
    debounce_frames: u32,
    vad_mode: VadMode,
    vocabulary_hints: &str,
    deps: &OrchestratorDeps,
) -> Result<WakeSignal, OrchestratorError> {
    // Every call here starts a fresh listening session after a gap where
    // `engine` wasn't fed any audio at all (the whole ack/listen/transcribe/
    // generate/speak turn) — reset its streaming state, or its cached score
    // from the *previous* wake (by definition at/above threshold) gets
    // handed back verbatim for the first few frames of this call, phantom-
    // firing a wake on nothing but stale state. See `WakewordEngine::reset`.
    engine.reset()?;
    let mut debouncer = WakeDebouncer::new(threshold, debounce_frames);
    // Configurable via `/config`'s VAD level setting — see
    // `parse_vad_mode`. Defaults to `Quality` (measured: it catches ~76% of
    // frames of quiet far-field speech vs ~59% for `VeryAggressive`, while
    // still rejecting steady room noise at ~1%), same as `listen_for_utterance`.
    let mut segmenter = UtteranceSegmenter::new(vad_mode, deps.trailing_silence_ms, deps.min_speech_ms);

    // Peak wake-word score over a rolling window, logged at DEBUG so
    // "I said the wake word and nothing happened" stays diagnosable
    // (`RUST_LOG=orchestrator=debug`) without spamming the normal log.
    let mut peak_score = f32::MIN;
    let mut frames_since_report = 0u32;
    const REPORT_EVERY_N_FRAMES: u32 = 250; // ~5s of audio at 20ms/frame

    loop {
        let frame = mic.recv().await.ok_or(OrchestratorError::MicStreamClosed)?;

        // --- Path 1: ONNX wake-word head ---
        let pcm16 = normalize_to_pcm16(&frame);
        let score = engine.process(&pcm16)?;
        peak_score = peak_score.max(score);
        frames_since_report += 1;
        if frames_since_report >= REPORT_EVERY_N_FRAMES {
            tracing::debug!(peak_score, threshold, "wakeword idle (no wake yet)");
            peak_score = f32::MIN;
            frames_since_report = 0;
        }
        if debouncer.push(score) {
            tracing::info!(score, "wake word detected (model)");
            return Ok(WakeSignal::WakeWord);
        }

        // --- Path 2: VAD-segmented utterance -> ASR -> fuzzy match ---
        let i16_frame = f32_to_i16_frame(&frame);
        let Some(SegmentEvent::UtteranceEnded(buf)) = segmenter.push_frame(&i16_frame)? else {
            continue;
        };

        let secs = buf.len() as f32 / vad::SAMPLE_RATE as f32;
        if !(IDLE_ASR_MIN_SECS..=IDLE_ASR_MAX_SECS).contains(&secs) {
            continue;
        }

        let transcription = match deps
            .asr
            .transcribe(i16_to_f32_normalized(&buf), vocabulary_hints)
            .await
        {
            Ok(t) => t,
            Err(e) => {
                // A failed transcription must not kill the hands-free loop —
                // just miss this utterance and keep listening.
                tracing::warn!(error = %e, "wake-phrase transcription failed; still listening");
                continue;
            }
        };
        let Some(text) = transcription.filtered.filter(|t| !t.trim().is_empty()) else {
            continue;
        };
        tracing::debug!(heard = %text, secs, "idle utterance (checking for wake phrase)");

        if let Some(m) = crate::wake_phrase::match_wake_phrase(&text) {
            tracing::info!(heard = %text, "wake phrase detected (speech)");
            return Ok(WakeSignal::SpokenPhrase {
                remainder: m.remainder,
            });
        }
    }
}

/// Diffusion denoising steps for TTS synthesis. Left at the value this
/// pipeline shipped with — unlike `TTS_SPEED` below, this is a real
/// quality/speed tradeoff (fewer steps measurably changes how the audio
/// sounds, not just how long it takes), and that isn't something to tune
/// blind without being able to listen to the result.
const TTS_STEPS: usize = 8;
/// Speech rate multiplier (>1.0 = faster). Nudged up from this pipeline's
/// original 1.05: unlike `TTS_STEPS`, this only affects pacing, not the
/// character of the voice, so it's a comparatively safe lever for "don't
/// make me wait as long" — every response is a little shorter to both
/// listen to and to synthesize (the diffusion latent is sized from the
/// predicted, sped-up duration, so shorter audio is also less compute).
const TTS_SPEED: f32 = 1.15;

/// Language passed to TTS for spoken responses. `text::preprocess_text`
/// (see the `tts` crate) applies per-language phonemization/number-reading
/// rules, so forcing the wrong one for a whole chunk mispronounces it
/// wholesale — not a subtle effect. This was previously hardcoded to `"en"`
/// while `play_ack`'s ack phrase used `"id"`, so every spoken *answer* was
/// phonemized as English even though `AppConfig.system_prompt` defaults the
/// LLM to replying in Bahasa Indonesia — heard as garbled/mixed-sounding
/// speech. `AppConfig.system_prompt` still tells the LLM to match whatever
/// language the user spoke, but the *TTS* pronunciation language is fixed
/// here to the project's default rather than detected per response.
const RESPONSE_TTS_LANG: &str = "id";

/// How often to poll [`PlaybackSink::is_drained`] while waiting for audio
/// to finish. Cheap (one lock check), so this can be short without costing
/// anything real.
const DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(30);

/// Extra time to stay muted after the sink reports its buffer drained, to
/// absorb the audio hardware's own output latency plus the room's acoustic
/// reverb tail — neither of which "buffer drained" can see, since that's a
/// software-side signal about the ring buffer, not the air.
const PLAYBACK_DRAIN_GRACE: Duration = Duration::from_millis(200);

/// Waits until `playback` has actually finished outputting everything
/// enqueued so far, then a fixed grace period.
///
/// `min_duration` (the nominal enqueued-audio length) is always waited out
/// first — it's the *only* signal available for a sink that doesn't track
/// real buffering (the browser `/ws/voice` sink, whose `is_drained` default
/// is unconditionally `true`; see its doc comment). For the physical `cpal`
/// sink this floor is essentially free — real playback reliably takes at
/// least this long anyway — while the subsequent `is_drained` poll is what
/// actually fixes the mic-hears-itself bug, since it can't finish early the
/// way an elapsed-time estimate could.
async fn wait_for_drain<P: PlaybackSink>(playback: &P, min_duration: Duration) {
    tokio::time::sleep(min_duration).await;
    while !playback.is_drained() {
        tokio::time::sleep(DRAIN_POLL_INTERVAL).await;
    }
    tokio::time::sleep(PLAYBACK_DRAIN_GRACE).await;
}

/// Mutes the mic, enqueues `samples`, waits out their *real* playback
/// completion (not an estimate), then unmutes.
///
/// Both callers (`play_ack`, `play_idle_earcon`) fire audio and, previously,
/// returned immediately — leaving the state machine free to start listening
/// again (`Listening`, or the next `wait_for_wake`) while that audio was
/// still audibly playing. With no acoustic echo cancellation on this board,
/// the mic then captured the tail of Fatih's *own* voice as if it were the
/// user, which is exactly what produced garbled, wrong-language transcripts
/// right after a wake or a timeout. Waiting for real completion here — not
/// just muting, and not just sleeping for the nominal audio duration, which
/// ignores the device's own output buffering — is what actually makes
/// speaking and listening take turns instead of overlapping.
async fn play_and_wait<S: FrameSource, P: PlaybackSink>(
    mic: &S,
    playback: &P,
    samples: Vec<f32>,
    sample_rate: u32,
) -> Result<(), OrchestratorError> {
    mic.set_muted(true);
    let duration = Duration::from_secs_f64(samples.len() as f64 / sample_rate as f64);
    playback.enqueue(samples, sample_rate)?;
    wait_for_drain(playback, duration).await;
    mic.set_muted(false);
    Ok(())
}

/// Plays the wake acknowledgement, synthesizing it at most once per
/// voice+phrase combination.
///
/// `ack_cache` holds `(voice_id, phrase, samples)`. It's keyed by both so a
/// voice *or* an ack phrase changed via `/config` still takes effect on the
/// next wake (architecture.md §8's hot-reload requirement) without paying
/// for TTS on every single wake — that synthesis sat directly between the
/// user finishing the wake word and hearing any response, so caching it is
/// the single biggest latency win in the loop.
async fn play_ack<S: FrameSource, P: PlaybackSink>(
    deps: &OrchestratorDeps,
    mic: &S,
    playback: &P,
    ack_cache: &mut Option<(String, String, Vec<f32>)>,
) -> Result<(), OrchestratorError> {
    let config = deps.db.get_config().await?;

    let samples = match ack_cache.as_ref() {
        Some((cached_voice, cached_phrase, samples))
            if cached_voice == &config.tts_voice && cached_phrase == &config.ack_phrase =>
        {
            samples.clone()
        }
        _ => {
            let Some(style) = deps.voice_styles.get(&config.tts_voice).cloned() else {
                tracing::warn!(voice = %config.tts_voice, "configured voice has no loaded style; skipping ack");
                return Ok(());
            };
            let samples = deps
                .tts
                .synthesize(config.ack_phrase.clone(), "id".to_string(), style, TTS_STEPS, TTS_SPEED)
                .await?;
            *ack_cache = Some((config.tts_voice.clone(), config.ack_phrase.clone(), samples.clone()));
            samples
        }
    };

    play_and_wait(mic, playback, samples, deps.tts.sample_rate as u32).await
}

/// A short two-tone chime (not synthesized speech) played when a wake was
/// triggered but no usable speech followed within the idle timeout —
/// PRD.md §5.1: "silently return to idle (with a short earcon, not dead
/// silence)".
async fn play_idle_earcon<S: FrameSource, P: PlaybackSink>(
    mic: &S,
    playback: &P,
) -> Result<(), OrchestratorError> {
    const SAMPLE_RATE: u32 = 16_000;
    let mut samples = Vec::new();
    for &freq in &[880.0f32, 660.0] {
        let tone_len = (SAMPLE_RATE as f32 * 0.09) as usize;
        for i in 0..tone_len {
            let t = i as f32 / SAMPLE_RATE as f32;
            let fade = ((i.min(tone_len - i)) as f32 / (SAMPLE_RATE as f32 * 0.01)).min(1.0);
            samples.push((2.0 * std::f32::consts::PI * freq * t).sin() * 0.2 * fade);
        }
    }
    play_and_wait(mic, playback, samples, SAMPLE_RATE).await
}

async fn listen_for_utterance<S: FrameSource>(
    mic: &mut S,
    idle_timeout: Duration,
    trailing_silence_ms: u32,
    min_speech_ms: u32,
    vad_mode: VadMode,
) -> Result<Option<Vec<i16>>, OrchestratorError> {
    // Configurable via `/config`'s VAD level setting — see `parse_vad_mode`.
    // Defaults to `Quality` (webrtc-vad's least-aggressive/most-sensitive
    // mode): the wake word itself is caught by a robust trained neural
    // classifier, but this stage hands off to webrtc-vad's much simpler
    // heuristic VAD to find where your actual question starts/ends.
    // `Aggressive`/`VeryAggressive` were tuned for filtering noisy telephony
    // channels and require a loud, close-talking signal to register as
    // speech at all; on a mic that's a normal room-distance away those
    // modes frequently fail to detect real speech as speech, so
    // `listen_for_utterance` just sits waiting until it silently
    // idle-times-out — the wake word fires, but nothing you say afterward
    // gets picked up. Only raise this if your mic is very close-talking and
    // you're getting false wakes/captures from room noise.
    let mut segmenter = UtteranceSegmenter::new(vad_mode, trailing_silence_ms, min_speech_ms);
    let deadline = tokio::time::sleep(idle_timeout);
    tokio::pin!(deadline);
    // Hard ceiling independent of `is_in_speech()` — the `idle_timeout`
    // above is disabled entirely while the VAD reports being mid-speech, so
    // sustained background noise (fan, echo) that keeps it perpetually
    // reporting "in speech" would otherwise wedge this state forever with no
    // recovery path.
    let hard_cap = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(hard_cap);

    loop {
        tokio::select! {
            frame = mic.recv() => {
                let frame = frame.ok_or(OrchestratorError::MicStreamClosed)?;
                let i16_frame = f32_to_i16_frame(&frame);
                match segmenter.push_frame(&i16_frame)? {
                    Some(SegmentEvent::UtteranceEnded(buf)) => return Ok(Some(buf)),
                    Some(SegmentEvent::SpeechStarted) => {
                        tracing::info!("voice captured, speaking now...");
                    }
                    None => {}
                }
            }
            () = &mut deadline, if !segmenter.is_in_speech() => {
                tracing::info!("idle timeout waiting for speech after wake");
                return Ok(None);
            }
            () = &mut hard_cap => {
                tracing::warn!("hit hard listening cap (30s); giving up on this utterance");
                return Ok(None);
            }
        }
    }
}

/// Drives GENERATING+SPEAKING together: pulls LLM tokens, hands complete
/// sentences to TTS as they're ready, and streams the resulting audio to the
/// playback sink.
///
/// No barge-in: the caller (`run_with`'s `Generating` arm) mutes the mic for
/// this whole call and there's no AEC on this board, so an interrupt watch
/// here could only ever react to Fatih's own voice, not the user's. Barge-in
/// was tried and removed — see git history if echo cancellation ever makes
/// it safe to bring back.
async fn speak_response<P: PlaybackSink>(
    playback: &P,
    tts: &Arc<SharedTtsEngine>,
    style: Option<&Arc<Style>>,
    mut llm_rx: tokio::sync::mpsc::Receiver<Result<String, llm::LlmError>>,
    db: &Db,
    conversation_id: &str,
    rag_sources: &[rag::RagSource],
    deps: &OrchestratorDeps,
) -> Result<(), OrchestratorError> {
    let mut chunker = SentenceChunker::new();
    let mut full_text = String::new();
    // Nominal (not measured) total duration of everything enqueued so far —
    // the floor `wait_for_drain` waits out before it starts polling for
    // real completion; see its doc comment.
    let mut total_audio_secs = 0.0f64;
    let mut spoke = false;

    while let Some(piece) = llm_rx.recv().await {
        match piece {
            Ok(text) => {
                full_text.push_str(&text);
                if let Some(tx) = &deps.response_tx {
                    let _ = tx.send(text.clone());
                }
                for chunk_text in chunker.push(&text) {
                    if let Some(style) = style {
                        if !spoke {
                            tracing::info!("generating voice... (speaking response)");
                        }
                        let samples = tts.synthesize(chunk_text, RESPONSE_TTS_LANG.to_string(), Arc::clone(style), TTS_STEPS, TTS_SPEED).await?;
                        total_audio_secs += samples.len() as f64 / tts.sample_rate as f64;
                        if !spoke {
                            spoke = true;
                            emit_state(deps, State::Speaking);
                        }
                        playback.enqueue(samples, tts.sample_rate as u32)?;
                    }
                }
            }
            Err(e) => {
                tracing::error!(error = %e, "generation error");
                break;
            }
        }
    }
    tracing::info!(chars = full_text.len(), "response generated");

    if let Some(remaining) = chunker.flush() {
        if let Some(style) = style {
            let samples = tts.synthesize(remaining, RESPONSE_TTS_LANG.to_string(), Arc::clone(style), TTS_STEPS, TTS_SPEED).await?;
            total_audio_secs += samples.len() as f64 / tts.sample_rate as f64;
            if !spoke {
                emit_state(deps, State::Speaking);
            }
            playback.enqueue(samples, tts.sample_rate as u32)?;
        }
    }

    persist_assistant_message(db, conversation_id, &full_text, rag_sources).await?;
    tracing::info!("finishing playback...");

    // Wait for the queued audio to actually finish playing. Previously this
    // compared wall-clock time elapsed since *generation started* against
    // total synthesized-audio duration, which undercounts real playback
    // time whenever TTS synthesis is slower than realtime — common enough
    // on this board that it was regularly unmuting the mic while audio was
    // still physically coming out of the speaker. `wait_for_drain` waits
    // out the nominal duration as a floor, then polls the sink's real
    // drained-buffer signal, so it can't finish early.
    wait_for_drain(playback, Duration::from_secs_f64(total_audio_secs)).await;
    tracing::info!("finished speaking, listening for wake word again");
    Ok(())
}

async fn persist_assistant_message(
    db: &Db,
    conversation_id: &str,
    text: &str,
    rag_sources: &[rag::RagSource],
) -> Result<(), OrchestratorError> {
    if text.is_empty() {
        return Ok(());
    }
    let message = db
        .create_message(
            conversation_id,
            MessageRole::Assistant,
            text.to_string(),
            None,
            !rag_sources.is_empty(),
        )
        .await?;
    for source in rag_sources {
        db.create_message_source(&message.id, &source.chunk_id, source.similarity_score)
            .await?;
    }
    Ok(())
}

/// Creates the session's conversation on first use, then reuses it — one
/// continuous conversation per `run_with` call (one physical hands-free
/// session, or one browser `/ws/voice` connection), not per-utterance.
async fn get_or_create_conversation(
    db: &Db,
    conversation_id: &mut Option<String>,
) -> Result<String, OrchestratorError> {
    if let Some(id) = conversation_id.as_ref() {
        return Ok(id.clone());
    }
    let id = db.create_conversation("voice").await?;
    *conversation_id = Some(id.clone());
    Ok(id)
}

/// Mirrors `api::routes::chat::build_chat_messages` (see its docs for the
/// trimming rationale) for the hands-free voice loop, which hits the exact
/// same "long conversation + RAG context can exceed n_ctx" problem.
async fn build_chat_messages(
    db: &Db,
    llm: &LlmEngine,
    conversation_id: &str,
    user_message: &str,
    rag_context: &rag::RagContext,
    max_tokens: i32,
) -> Result<Vec<ChatMessage>, OrchestratorError> {
    let config = db.get_config().await?;
    let history = db.list_conversation_messages(conversation_id).await?;

    let system = ChatMessage {
        role: "system".to_string(),
        content: config.system_prompt,
    };
    let mut history_messages: Vec<ChatMessage> = history
        .iter()
        .map(|m| ChatMessage {
            role: m.role.as_str().to_string(),
            content: m.text.clone(),
        })
        .collect();
    let mut rag_chunk_budget = rag_context.sources.len();
    let mut user_content = user_message.to_string();

    let budget = llm.n_ctx() as i32 - max_tokens;

    loop {
        let mut candidate = Vec::with_capacity(history_messages.len() + 3);
        candidate.push(system.clone());
        candidate.extend(history_messages.iter().cloned());
        if let Some(block) = rag_context.render_context_block(rag_chunk_budget) {
            candidate.push(ChatMessage {
                role: "system".to_string(),
                content: block,
            });
        }
        candidate.push(ChatMessage {
            role: "user".to_string(),
            content: user_content.clone(),
        });

        let prompt = llm.format_chat_prompt(&candidate)?;
        let n_tokens = llm.count_tokens(&prompt)? as i32;
        if n_tokens <= budget {
            return Ok(candidate);
        }

        if !history_messages.is_empty() {
            history_messages.remove(0);
        } else if rag_chunk_budget > 0 {
            rag_chunk_budget -= 1;
        } else if user_content.chars().count() > 200 {
            let keep = (user_content.chars().count() * 3) / 4;
            user_content = user_content.chars().take(keep).collect();
        } else {
            return Ok(candidate);
        }
    }
}

fn i16_to_f32_normalized(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| s as f32 / i16::MAX as f32).collect()
}
