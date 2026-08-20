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

pub mod mcu_intent;
mod wake_phrase;

pub use mcu_intent::{extract as extract_motion_intent, MotionIntent, MOTION_PROMPT};
pub use wake_phrase::{match_wake_phrase, WakeMatch};

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use audio::{MicStream, PlaybackQueue};
use db::{Db, MessageRole};
use llm::{Backend, ChatEngine, ChatMessage, GenerationConfig};
use tts::{SentenceChunker, SpeechEngine, Style};
use vad::{f32_to_i16_frame, SegmentEvent, UtteranceSegmenter, VadMode};
use wakeword::{normalize_to_pcm16, WakeDebouncer, WakewordEngine};

/// Whether a spoken reply finished or was cut short by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakOutcome {
    /// The whole reply was generated and played.
    Completed,
    /// The wake word was heard during playback: audio was flushed and the
    /// remaining generation dropped.
    Interrupted,
}

/// Watches live mic frames for the wake word while the robot is speaking, so
/// it can be cut off mid-sentence.
///
/// Wake-word gated rather than VAD gated on purpose — see `speak_response`'s
/// "Barge-in" section for why an energy trigger is unusable without echo
/// cancellation on this board.
pub struct WakeInterrupt<'a, S: FrameSource> {
    mic: &'a mut S,
    engine: &'a mut WakewordEngine,
    debouncer: WakeDebouncer,
    /// Set once detection fires. `select!` collapses "stream ended" and
    /// "interrupted" into the same branch result, so the caller needs this to
    /// tell them apart.
    fired: bool,
}

impl<'a, S: FrameSource> WakeInterrupt<'a, S> {
    pub fn new(
        mic: &'a mut S,
        engine: &'a mut WakewordEngine,
        threshold: f32,
        debounce_frames: u32,
    ) -> Result<Self, OrchestratorError> {
        // Same rationale as `wait_for_wake`: without a reset the score cached
        // from the wake that *started* this turn is still at/above threshold
        // and would instantly "interrupt" the reply it just triggered.
        engine.reset()?;
        Ok(Self {
            mic,
            engine,
            debouncer: WakeDebouncer::new(threshold, debounce_frames),
            fired: false,
        })
    }

    /// Whether the wake word was heard during this reply.
    pub fn fired(&self) -> bool {
        self.fired
    }

    /// Resolves only when the wake word is heard. Intended for `select!`, so
    /// it stays pending for the whole reply if the user never interrupts.
    async fn wait(&mut self) -> Result<(), OrchestratorError> {
        loop {
            let frame = self
                .mic
                .recv()
                .await
                .ok_or(OrchestratorError::MicStreamClosed)?;
            let pcm16 = normalize_to_pcm16(&frame);
            let score = self.engine.process(&pcm16)?;
            if self.debouncer.push(score) {
                tracing::info!(score, "wake word during playback — interrupting");
                self.fired = true;
                return Ok(());
            }
        }
    }
}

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
    /// Immediately stops playback and drops everything queued (barge-in).
    /// Default no-op so sinks with nothing to flush stay trivial.
    fn interrupt(&self) {}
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
    fn interrupt(&self) {
        if let Err(e) = PlaybackQueue::interrupt(self) {
            tracing::warn!(error = %e, "failed to flush playback on barge-in");
        }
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
    fn interrupt(&self) {
        if let Err(e) = PlaybackQueue::interrupt(self) {
            tracing::warn!(error = %e, "failed to flush playback on barge-in");
        }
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
    pub llm: Arc<ChatEngine>,
    pub asr: Arc<asr::TranscriptionEngine>,
    pub tts: Arc<SpeechEngine>,
    pub voice_styles: Arc<HashMap<String, Arc<Style>>>,
    pub embedder: Arc<rag::SharedEmbeddingEngine>,
    pub rag_index: Arc<tokio::sync::RwLock<rag::RetrievalIndex>>,
    pub wakeword_paths: WakewordPaths,
    /// Optional microcontroller link. `None` when `/config`'s MCU mode is
    /// off, which is the default — everything below simply skips motion.
    pub mcu: Option<mcu::McuLink>,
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
    /// transcript of what the robot is saying, not just play the audio. `None`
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
    let mut ack_cache: Option<AckCache> = None;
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
                if config.robot_mode == "natural" {
                    // No wake gate: the next thing VAD segments *is* the
                    // question. Skips Ack too — there's nothing to
                    // acknowledge when the user never had to summon it.
                    tracing::debug!("natural mode: listening for speech without a wake word");
                    pending_question = None;
                    noise_retries = 0;
                    state = State::Listening;
                    continue;
                }
                match wait_for_wake(
                    &mut mic,
                    &mut wakeword_engine,
                    config.wake_threshold as f32,
                    deps.wake_debounce_frames,
                    parse_vad_mode(&config.vad_mode),
                    &config.vocabulary_hints,
                    &config.wake_phrase,
                    &stt_backend_from(&config),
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
                    .transcribe(
                        &stt_backend_from(&config),
                        samples_f32,
                        &config.vocabulary_hints,
                    )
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
                // Read here rather than reusing the `IdleListening` config:
                // that one is several awaits old by now, and this is cheap.
                let motion_enabled =
                    deps.mcu.is_some() && deps.db.get_config().await?.mcu_motion_from_llm;
                let chat_messages = build_chat_messages(
                    &deps.db,
                    &deps.llm,
                    &conv_id,
                    &user_text,
                    &rag_context,
                    gen_config.max_tokens,
                    motion_enabled,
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

                let backend = backend_for(&deps.db).await?;
                let rx = deps
                    .llm
                    .generate_chat_stream(&backend, &chat_messages, gen_config)?;

                let config = deps.db.get_config().await?;
                let style = deps.voice_styles.get(&config.tts_voice).cloned();

                // Muted for the whole thinking+speaking phase, not just
                // while audio is actually playing — there's no AEC on this
                // board, so an open mic here picks up the robot's own voice
                // (and its room echo/tail) as if it were the user, which is
                // exactly what was producing nonsense-language transcripts.
                // Unmuted unconditionally before the `?`, so an error mid
                // speech (e.g. a TTS failure) can never leave the mic
                // permanently deaf.
                mic.set_muted(true);
                // Barge-in needs the mic live during playback, so it is only
                // muted when the feature is off. Muting is what makes the
                // no-AEC case safe; see `speak_response`'s Barge-in section.
                let barge_in = config.barge_in_enabled;
                let mut interrupt = if barge_in {
                    mic.set_muted(false);
                    Some(WakeInterrupt::new(
                        &mut mic,
                        &mut wakeword_engine,
                        config.wake_threshold as f32,
                        deps.wake_debounce_frames,
                    )?)
                } else {
                    None
                };
                let outcome = speak_response(
                    &playback,
                    &deps.tts,
                    &tts_backend_from(&config),
                    style.as_ref(),
                    tts_lang_code(&config.default_language),
                    rx,
                    &deps.db,
                    &conv_id,
                    &rag_context.sources,
                    &deps,
                    interrupt.as_mut(),
                    motion_enabled,
                )
                .await;
                // `interrupt` borrowed `mic`; NLL ends that borrow at its last
                // use above, so the mic is free to re-mute here.
                mic.set_muted(false);

                match outcome? {
                    // Cut off mid-reply: go straight back to listening for the
                    // follow-up rather than making the user wake it again.
                    SpeakOutcome::Interrupted => {
                        noise_retries = 0;
                        pending_question = None;
                        State::Listening
                    }
                    SpeakOutcome::Completed => State::IdleListening,
                }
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
        .transcribe(
            &stt_backend_from(&config),
            samples_f32,
            &config.vocabulary_hints,
        )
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
        deps.mcu.is_some() && config.mcu_motion_from_llm,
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

    let backend = backend_from(&config);
    let rx = deps
        .llm
        .generate_chat_stream(&backend, &chat_messages, gen_config)?;
    let style = deps.voice_styles.get(&config.tts_voice).cloned();
    speak_response(
        playback,
        &deps.tts,
        &tts_backend_from(&config),
        style.as_ref(),
        tts_lang_code(&config.default_language),
        rx,
        &deps.db,
        &conv_id,
        &rag_context.sources,
        deps,
        // Push-to-talk has no continuous mic stream on the server side — the
        // phone releases the button instead, which is its own interrupt.
        None::<&mut WakeInterrupt<'_, audio::MicStream>>,
        deps.mcu.is_some() && config.mcu_motion_from_llm,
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
///    speech, so it misses plenty of real voices and pronunciations. Its
///    target phrase is fixed by the model's trained weights (default
///    deployment: "fatih") and does not follow `wake_phrase` below — only
///    an offline retrain changes it (CLAUDE.md).
/// 2. VAD segmentation + ASR + fuzzy phrase match against `wake_phrase`
///    (`AppConfig.wake_phrase`, `/config`'s "Wake word" field) — costs a
///    transcription per utterance, but recognizes "fatih", "hello fatih",
///    "fatik", "fateh" and friends (or the same fuzziness for whatever
///    phrase is configured) regardless of whose voice it is.
///
/// Path 2 exists because path 1 alone left the robot simply not responding
/// for users whose pronunciation the synthetic training set never covered —
/// no error, no feedback, just silence. Path 1 is kept because when it does
/// fire it is far faster and cheaper than transcribing. Because both run in
/// parallel and either firing wakes the robot, setting `wake_phrase` to
/// something other than the model's trained phrase *adds* a spoken alias
/// via the slower path rather than replacing the fast path's phrase.
async fn wait_for_wake<S: FrameSource>(
    mic: &mut S,
    engine: &mut WakewordEngine,
    threshold: f32,
    debounce_frames: u32,
    vad_mode: VadMode,
    vocabulary_hints: &str,
    wake_phrase: &str,
    stt_backend: &asr::Backend,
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
            .transcribe(stt_backend, i16_to_f32_normalized(&buf), vocabulary_hints)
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

        if let Some(m) = crate::wake_phrase::match_wake_phrase(&text, wake_phrase) {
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

/// Maps `AppConfig.default_language` ("indonesian"/"english"/"arabic", see
/// `db::DEFAULT_LANGUAGES`) to the short code `tts::text::preprocess_text`
/// expects (see `tts::AVAILABLE_LANGS`) for spoken responses and the wake
/// acknowledgement phrase. `text::preprocess_text` applies per-language
/// phonemization/number-reading rules, so passing the wrong one for a whole
/// chunk mispronounces it wholesale — not a subtle effect. This used to be
/// a hardcoded constant (`"id"`, previously `"en"` — see git history for
/// the mismatched-pronunciation bug that caused that first fix); it's now
/// derived from `/config`'s language selector on every turn instead, so
/// changing the default there actually changes what gets spoken. Falls
/// back to `"id"` for an unrecognized value, matching the old default.
fn tts_lang_code(default_language: &str) -> &'static str {
    match default_language {
        "english" => "en",
        "arabic" => "ar",
        _ => "id",
    }
}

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
/// the mic then captured the tail of the robot's *own* voice as if it were the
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
/// `ack_cache` holds [`AckCache`]. It's keyed by
/// all three so a voice, an ack phrase, *or* the default language changed
/// via `/config` still takes effect on the next wake (architecture.md §8's
/// hot-reload requirement) without paying for TTS on every single wake —
/// that synthesis sat directly between the user finishing the wake word and
/// hearing any response, so caching it is the single biggest latency win in
/// the loop.
async fn play_ack<S: FrameSource, P: PlaybackSink>(
    deps: &OrchestratorDeps,
    mic: &S,
    playback: &P,
    ack_cache: &mut Option<AckCache>,
) -> Result<(), OrchestratorError> {
    let config = deps.db.get_config().await?;
    let lang = tts_lang_code(&config.default_language);

    let (samples, sample_rate) = match ack_cache.as_ref() {
        Some(cached)
            if cached.voice == config.tts_voice
                && cached.phrase == config.ack_phrase
                && cached.lang == lang =>
        {
            (cached.samples.clone(), cached.sample_rate)
        }
        _ => {
            let Some(style) = deps.voice_styles.get(&config.tts_voice).cloned() else {
                tracing::warn!(voice = %config.tts_voice, "configured voice has no loaded style; skipping ack");
                return Ok(());
            };
            let out = deps
                .tts
                .synthesize(
                    &tts_backend_from(&config),
                    config.ack_phrase.clone(),
                    lang.to_string(),
                    style,
                    TTS_STEPS,
                    TTS_SPEED,
                )
                .await?;
            let (samples, sample_rate) = (out.samples, out.sample_rate);
            *ack_cache = Some(AckCache {
                voice: config.tts_voice.clone(),
                phrase: config.ack_phrase.clone(),
                lang: lang.to_string(),
                samples: samples.clone(),
                sample_rate,
            });
            (samples, sample_rate)
        }
    };

    play_and_wait(mic, playback, samples, sample_rate).await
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
/// ## Barge-in
///
/// When `interrupt` is `Some`, saying the wake word during playback cuts the
/// reply off: playback is flushed, the generation stream is dropped, and the
/// caller returns to listening.
///
/// It is **wake-word gated, not VAD gated**, and that is a hardware
/// constraint rather than a preference: this board has no acoustic echo
/// cancellation, so with the mic live during playback an energy/VAD trigger
/// fires on the robot's own voice. The trained ONNX head does not, because
/// the robot never utters its own wake word. An earlier any-speech barge-in
/// was removed for exactly this reason — see git history.
async fn speak_response<P: PlaybackSink, S: FrameSource>(
    playback: &P,
    tts: &Arc<SpeechEngine>,
    tts_backend: &tts::Backend,
    style: Option<&Arc<Style>>,
    response_lang: &str,
    mut llm_rx: tokio::sync::mpsc::Receiver<Result<String, llm::LlmError>>,
    db: &Db,
    conversation_id: &str,
    rag_sources: &[rag::RagSource],
    deps: &OrchestratorDeps,
    mut interrupt: Option<&mut WakeInterrupt<'_, S>>,
    motion_enabled: bool,
) -> Result<SpeakOutcome, OrchestratorError> {
    let mut chunker = SentenceChunker::new();
    let mut full_text = String::new();
    // Only engaged when the assistant is allowed to emit motion; otherwise
    // every piece passes through untouched, exactly as before.
    let mut block_filter = motion_enabled.then(mcu_intent::BlockFilter::new);
    // Nominal (not measured) total duration of everything enqueued so far —
    // the floor `wait_for_drain` waits out before it starts polling for
    // real completion; see its doc comment.
    let mut total_audio_secs = 0.0f64;
    let mut spoke = false;

    'generate: while let Some(piece) = match interrupt.as_mut() {
        // Race the next token against the wake word. `wait` only resolves on
        // a detection, so an uninterrupted reply behaves exactly as before.
        Some(watch) => tokio::select! {
            biased;
            res = watch.wait() => {
                res?;
                None
            }
            piece = llm_rx.recv() => piece,
        },
        None => llm_rx.recv().await,
    } {
        match piece {
            Ok(text) => {
                full_text.push_str(&text);
                // The command block must never reach TTS or the live
                // transcript feed — it would be read aloud / shown as text.
                let speakable = match block_filter.as_mut() {
                    Some(f) => f.push(&text),
                    None => text.clone(),
                };
                if speakable.is_empty() {
                    continue;
                }
                if let Some(tx) = &deps.response_tx {
                    let _ = tx.send(speakable.clone());
                }
                for chunk_text in chunker.push(&speakable) {
                    if let Some(style) = style {
                        if !spoke {
                            tracing::info!("generating voice... (speaking response)");
                        }
                        let out = tts
                            .synthesize(
                                tts_backend,
                                chunk_text,
                                response_lang.to_string(),
                                Arc::clone(style),
                                TTS_STEPS,
                                TTS_SPEED,
                            )
                            .await?;
                        let (samples, sample_rate) = (out.samples, out.sample_rate);
                        total_audio_secs += samples.len() as f64 / sample_rate as f64;
                        if !spoke {
                            spoke = true;
                            emit_state(deps, State::Speaking);
                        }
                        playback.enqueue(samples, sample_rate)?;
                    }
                }
            }
            Err(e) => {
                tracing::error!(error = %e, "generation error");
                break 'generate;
            }
        }
    }

    // `select!` above yields `None` both for "stream finished" and "wake word
    // heard"; distinguish them by asking the watcher whether it fired.
    if interrupt.as_ref().is_some_and(|w| w.fired()) {
        return finish_interrupted(playback, db, conversation_id, &full_text, rag_sources, deps)
            .await;
    }
    tracing::info!(chars = full_text.len(), "response generated");

    // A withheld partial tag that never became one is ordinary text.
    if let Some(tail) = block_filter.as_mut().map(|f| f.flush()) {
        if !tail.is_empty() {
            for chunk_text in chunker.push(&tail) {
                if let Some(style) = style {
                    let out = tts
                        .synthesize(
                            tts_backend,
                            chunk_text,
                            response_lang.to_string(),
                            Arc::clone(style),
                            TTS_STEPS,
                            TTS_SPEED,
                        )
                        .await?;
                    total_audio_secs += out.samples.len() as f64 / out.sample_rate as f64;
                    playback.enqueue(out.samples, out.sample_rate)?;
                }
            }
        }
    }

    // Motion is dispatched once the reply is complete: the block is emitted
    // last, so this is the earliest point it can be parsed in full.
    if let Some(link) = deps.mcu.as_ref() {
        let intent = mcu_intent::extract(&full_text);
        dispatch_motion(link, &intent.commands);
    }

    if let Some(remaining) = chunker.flush() {
        if let Some(style) = style {
            let out = tts
                .synthesize(
                    tts_backend,
                    remaining,
                    response_lang.to_string(),
                    Arc::clone(style),
                    TTS_STEPS,
                    TTS_SPEED,
                )
                .await?;
            let (samples, sample_rate) = (out.samples, out.sample_rate);
            total_audio_secs += samples.len() as f64 / sample_rate as f64;
            if !spoke {
                emit_state(deps, State::Speaking);
            }
            playback.enqueue(samples, sample_rate)?;
        }
    }

    // Persist what was *said*, not the raw reply — a stored transcript full
    // of JSON would poison the conversation history fed back next turn.
    let persisted = if deps.mcu.is_some() {
        mcu_intent::extract(&full_text).spoken_text
    } else {
        full_text.clone()
    };
    persist_assistant_message(db, conversation_id, &persisted, rag_sources).await?;
    tracing::info!("finishing playback...");

    // Wait for the queued audio to actually finish playing. Previously this
    // compared wall-clock time elapsed since *generation started* against
    // total synthesized-audio duration, which undercounts real playback
    // time whenever TTS synthesis is slower than realtime — common enough
    // on this board that it was regularly unmuting the mic while audio was
    // still physically coming out of the speaker. `wait_for_drain` waits
    // out the nominal duration as a floor, then polls the sink's real
    // drained-buffer signal, so it can't finish early.
    // Barge-in stays live through playback too — most of the audio is still
    // queued at this point, so this is where an interruption usually lands.
    let drained = match interrupt.as_mut() {
        Some(watch) => {
            tokio::select! {
                biased;
                res = watch.wait() => { res?; false }
                () = wait_for_drain(playback, Duration::from_secs_f64(total_audio_secs)) => true,
            }
        }
        None => {
            wait_for_drain(playback, Duration::from_secs_f64(total_audio_secs)).await;
            true
        }
    };
    if !drained {
        playback.interrupt();
        tracing::info!("playback interrupted by wake word");
        return Ok(SpeakOutcome::Interrupted);
    }
    tracing::info!("finished speaking, listening again");
    Ok(SpeakOutcome::Completed)
}

/// Sends any motion the assistant asked for.
///
/// Best-effort and non-blocking: `McuLink::send` queues and returns, so a
/// wedged controller can never delay speech. Emotions are sent first so the
/// face changes as the reply begins rather than after the movement finishes.
pub fn dispatch_motion(link: &mcu::McuLink, commands: &[mcu::Command]) {
    if commands.is_empty() {
        return;
    }
    let (expressions, motions): (Vec<_>, Vec<_>) =
        commands.iter().partition(|c| !c.is_motion());
    for c in expressions.into_iter().chain(motions) {
        tracing::info!(command = ?c, "sending robot command");
        link.send(c.clone());
    }
}

/// Common path when the user cuts the robot off: flush queued audio, keep
/// whatever was already said in the transcript, and report back.
///
/// The partial reply is still persisted — it was spoken aloud, so a
/// conversation history that omits it would misrepresent what happened.
async fn finish_interrupted<P: PlaybackSink>(
    playback: &P,
    db: &Db,
    conversation_id: &str,
    full_text: &str,
    rag_sources: &[rag::RagSource],
    _deps: &OrchestratorDeps,
) -> Result<SpeakOutcome, OrchestratorError> {
    playback.interrupt();
    persist_assistant_message(db, conversation_id, full_text, rag_sources).await?;
    tracing::info!(chars = full_text.len(), "reply interrupted by the user");
    Ok(SpeakOutcome::Interrupted)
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

/// The engine that should answer this turn, from an already-loaded config.
/// Falls back to the local model when the cloud backend is selected but not
/// fully configured — see `llm::Backend::from_config`.
/// The synthesized wake acknowledgement, cached across wakes.
///
/// Carries its own `sample_rate` because the cache can outlive a backend
/// switch: audio synthesized at 24 kHz by a cloud voice replayed at the local
/// engine's 44.1 kHz would come out chipmunked.
struct AckCache {
    voice: String,
    phrase: String,
    lang: String,
    samples: Vec<f32>,
    sample_rate: u32,
}

fn tts_backend_from(config: &db::AppConfig) -> tts::Backend {
    tts::Backend::from_config(
        &config.tts_backend,
        &config.openrouter_api_key,
        &config.openrouter_tts_model,
        &config.openrouter_tts_voice,
    )
}

fn stt_backend_from(config: &db::AppConfig) -> asr::Backend {
    asr::Backend::from_config(
        &config.stt_backend,
        &config.openrouter_api_key,
        &config.openrouter_stt_model,
    )
}

fn backend_from(config: &db::AppConfig) -> Backend {
    Backend::from_config(
        &config.llm_backend,
        &config.openrouter_api_key,
        &config.openrouter_model,
    )
}

/// Same, for call sites that don't already hold a config.
async fn backend_for(db: &Db) -> Result<Backend, OrchestratorError> {
    Ok(backend_from(&db.get_config().await?))
}

/// Resolves the conversation this session should write into, then reuses it
/// for the rest of the session — one continuous conversation per `run_with`
/// call (one physical hands-free session, or one browser `/ws/voice`
/// connection), not per-utterance.
///
/// On the *first* use of a session it will resume the most recent voice
/// conversation if one is still fresh (`AppConfig::conversation_resume_
/// minutes`), rather than always opening a blank one. Without this, memory
/// silently ended at the session boundary: a phone that backgrounds the
/// `/ptt` tab drops its WebSocket, and reconnecting used to land in a brand
/// new conversation with no idea what had just been discussed — which reads
/// to the user as the robot having no memory at all, even though history
/// within a session was working fine. Set the setting to 0 to get the old
/// always-fresh behavior back.
async fn get_or_create_conversation(
    db: &Db,
    conversation_id: &mut Option<String>,
) -> Result<String, OrchestratorError> {
    if let Some(id) = conversation_id.as_ref() {
        return Ok(id.clone());
    }
    let resume_minutes = db.get_config().await?.conversation_resume_minutes;
    if let Some(id) = db.latest_active_conversation("voice", resume_minutes).await? {
        tracing::info!(
            conversation_id = %id,
            resume_minutes,
            "resuming recent voice conversation (set conversation_resume_minutes=0 in /config \
             to always start a fresh one)"
        );
        *conversation_id = Some(id.clone());
        return Ok(id);
    }
    let id = db.create_conversation("voice").await?;
    tracing::info!(conversation_id = %id, "started a new voice conversation");
    *conversation_id = Some(id.clone());
    Ok(id)
}

/// Mirrors `api::routes::chat::build_chat_messages` (see its docs for the
/// trimming rationale) for the hands-free voice loop, which hits the exact
/// same "long conversation + RAG context can exceed n_ctx" problem.
async fn build_chat_messages(
    db: &Db,
    llm: &ChatEngine,
    conversation_id: &str,
    user_message: &str,
    rag_context: &rag::RagContext,
    max_tokens: i32,
    motion_enabled: bool,
) -> Result<Vec<ChatMessage>, OrchestratorError> {
    let config = db.get_config().await?;
    let history = db.list_conversation_messages(conversation_id).await?;

    let system = ChatMessage {
        role: "system".to_string(),
        content: format!(
            "{}{}{}",
            config.system_prompt,
            db::language_directive(&config.default_language),
            // Only carried while motion is actually available — it is a
            // meaningful chunk of prompt, and prompt length is latency here.
            if motion_enabled { mcu_intent::MOTION_PROMPT } else { "" }
        ),
    };
    let mut history_messages: Vec<ChatMessage> =
        db::history_window(&history, config.conversation_memory_turns)
            .iter()
            .map(|m| ChatMessage {
                role: m.role.as_str().to_string(),
                content: m.text.clone(),
            })
            .collect();
    let mut rag_chunk_budget = rag_context.sources.len();
    let mut user_content = user_message.to_string();

    // Measured against whichever engine will answer: exact tokens for the
    // local model, an estimate for a cloud one (see `llm::ChatEngine`).
    let backend = backend_from(&config);
    let budget = llm.prompt_budget(&backend, max_tokens);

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

        let n_tokens = llm.count_prompt_tokens(&backend, &candidate)?;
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
