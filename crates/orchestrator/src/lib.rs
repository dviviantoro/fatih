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
use std::time::{Duration, Instant};

use audio::{MicStream, PlaybackQueue};
use db::{Db, MessageRole};
use llm::{ChatMessage, GenerationConfig, LlmEngine};
use tts::{SentenceChunker, SharedTtsEngine, Style};
use vad::{f32_to_i16_frame, SegmentEvent, UtteranceSegmenter, VadGate, VadMode};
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
}

impl FrameSource for MicStream {
    async fn recv(&mut self) -> Option<Vec<f32>> {
        MicStream::recv(self).await
    }
}

/// A sink for synthesized audio — implemented by [`audio::PlaybackQueue`]
/// (physical `cpal` speaker) and, in the `api` crate, by a WebSocket-fed
/// equivalent that streams chunks to the browser instead of a speaker.
pub trait PlaybackSink: Send + Sync {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), OrchestratorError>;
    /// Immediately stops playback and drops everything queued (barge-in).
    fn interrupt(&self) -> Result<(), OrchestratorError>;
}

impl PlaybackSink for PlaybackQueue {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), OrchestratorError> {
        PlaybackQueue::enqueue(self, samples, sample_rate).map_err(OrchestratorError::from)
    }
    fn interrupt(&self) -> Result<(), OrchestratorError> {
        PlaybackQueue::interrupt(self).map_err(OrchestratorError::from)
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
    /// Consecutive above-threshold VAD frames required during `SPEAKING`
    /// before treating it as a genuine barge-in rather than noise/echo.
    pub barge_in_debounce_frames: u32,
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

/// Runs the hands-free loop against the physical `cpal` mic/speaker,
/// forever (or until a fatal I/O error). Intended for the server's
/// background hands-free task — see [`run_with`] for the browser-session
/// equivalent.
pub async fn run(deps: OrchestratorDeps) -> Result<(), OrchestratorError> {
    let mic = MicStream::start(vad::FRAME_SAMPLES)?;
    let playback = PlaybackQueue::start()?;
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
    // Synthesized ack audio, cached across wakes (keyed by voice id, so a
    // voice change via /config still takes effect). Re-synthesizing "Yes
    // bos!" on every single wake added most of a second of dead air before
    // the robot answered.
    let mut ack_cache: Option<(String, Vec<f32>)> = None;

    loop {
        state = match state {
            State::IdleListening => {
                let config = deps.db.get_config().await?;
                match wait_for_wake(
                    &mut mic,
                    &mut wakeword_engine,
                    config.wake_threshold as f32,
                    deps.wake_debounce_frames,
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
                tracing::info!("wake detected — replying \"Yes bos!\"");
                play_ack(&deps, &playback, &mut ack_cache).await?;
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
                        play_idle_earcon(&playback)?;
                        State::IdleListening
                    }
                }
            }
            State::Transcribing => {
                let pcm16 = pending_utterance.take().unwrap_or_default();
                let samples_f32 = i16_to_f32_normalized(&pcm16);
                let transcription = deps.asr.transcribe(samples_f32).await?;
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
                        tracing::info!(
                            raw = %transcription.raw,
                            "transcription was empty/noise after filtering, going back to sleep"
                        );
                        State::IdleListening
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
                let gen_config = GenerationConfig::default();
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

                let outcome = speak_response(
                    &mut mic,
                    &playback,
                    &deps.tts,
                    style.as_ref(),
                    rx,
                    deps.barge_in_debounce_frames,
                    &deps.db,
                    &conv_id,
                    &rag_context.sources,
                    &deps,
                )
                .await?;

                match outcome {
                    SpeakOutcome::BargeIn => State::Listening,
                    SpeakOutcome::Completed => State::IdleListening,
                }
            }
            State::Speaking => unreachable!("Speaking is handled inline within Generating"),
        };
        emit_state(&deps, state);
    }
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
    deps: &OrchestratorDeps,
) -> Result<WakeSignal, OrchestratorError> {
    let mut debouncer = WakeDebouncer::new(threshold, debounce_frames);
    // Same VAD settings as `listen_for_utterance` — see its comment for why
    // `Quality` (measured: it catches ~76% of frames of quiet far-field
    // speech vs ~59% for `VeryAggressive`, while still rejecting steady room
    // noise at ~1%).
    let mut segmenter = UtteranceSegmenter::new(
        VadMode::Quality,
        deps.trailing_silence_ms,
        deps.min_speech_ms,
    );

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

        let transcription = match deps.asr.transcribe(i16_to_f32_normalized(&buf)).await {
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

/// What the robot says the moment it wakes, before it has heard the question.
const ACK_PHRASE: &str = "Yes bos!";

/// Plays the wake acknowledgement, synthesizing it at most once per voice.
///
/// `ack_cache` holds `(voice_id, samples)`. It's keyed by voice so a voice
/// changed via `/config` still takes effect on the next wake (architecture.md
/// §8's hot-reload requirement) without paying for TTS on every single wake —
/// that synthesis sat directly between the user finishing the wake word and
/// hearing any response, so caching it is the single biggest latency win in
/// the loop.
async fn play_ack<P: PlaybackSink>(
    deps: &OrchestratorDeps,
    playback: &P,
    ack_cache: &mut Option<(String, Vec<f32>)>,
) -> Result<(), OrchestratorError> {
    let config = deps.db.get_config().await?;

    if let Some((cached_voice, samples)) = ack_cache.as_ref() {
        if cached_voice == &config.tts_voice {
            playback.enqueue(samples.clone(), deps.tts.sample_rate as u32)?;
            return Ok(());
        }
    }

    let Some(style) = deps.voice_styles.get(&config.tts_voice).cloned() else {
        tracing::warn!(voice = %config.tts_voice, "configured voice has no loaded style; skipping ack");
        return Ok(());
    };
    let samples = deps
        .tts
        .synthesize(ACK_PHRASE.to_string(), "id".to_string(), style, 8, 1.05)
        .await?;
    *ack_cache = Some((config.tts_voice, samples.clone()));
    playback.enqueue(samples, deps.tts.sample_rate as u32)?;
    Ok(())
}

/// A short two-tone chime (not synthesized speech) played when a wake was
/// triggered but no usable speech followed within the idle timeout —
/// PRD.md §5.1: "silently return to idle (with a short earcon, not dead
/// silence)".
fn play_idle_earcon<P: PlaybackSink>(playback: &P) -> Result<(), OrchestratorError> {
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
    playback.enqueue(samples, SAMPLE_RATE)?;
    Ok(())
}

async fn listen_for_utterance<S: FrameSource>(
    mic: &mut S,
    idle_timeout: Duration,
    trailing_silence_ms: u32,
    min_speech_ms: u32,
) -> Result<Option<Vec<i16>>, OrchestratorError> {
    // `Quality` (webrtc-vad's least-aggressive/most-sensitive mode) — the
    // wake word itself is caught by a robust trained neural classifier, but
    // this stage hands off to webrtc-vad's much simpler heuristic VAD to
    // find where your actual question starts/ends. `Aggressive` mode was
    // tuned for filtering noisy telephony channels and requires a loud,
    // close-talking signal to register as speech at all; on a mic that's a
    // normal room-distance away it was frequently failing to detect real
    // speech as speech, so `listen_for_utterance` just sat waiting until it
    // silently idle-timed-out — the wake word fires, but nothing you say
    // afterward gets picked up.
    let mut segmenter = UtteranceSegmenter::new(VadMode::Quality, trailing_silence_ms, min_speech_ms);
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

enum SpeakOutcome {
    Completed,
    BargeIn,
}

/// Drives GENERATING+SPEAKING together: pulls LLM tokens, hands complete
/// sentences to TTS as they're ready, and streams the resulting audio to the
/// playback sink — while concurrently watching the mic for barge-in.
#[allow(clippy::too_many_arguments)]
async fn speak_response<S: FrameSource, P: PlaybackSink>(
    mic: &mut S,
    playback: &P,
    tts: &Arc<SharedTtsEngine>,
    style: Option<&Arc<Style>>,
    mut llm_rx: tokio::sync::mpsc::Receiver<Result<String, llm::LlmError>>,
    barge_in_debounce_frames: u32,
    db: &Db,
    conversation_id: &str,
    rag_sources: &[rag::RagSource],
    deps: &OrchestratorDeps,
) -> Result<SpeakOutcome, OrchestratorError> {
    let mut chunker = SentenceChunker::new();
    let mut full_text = String::new();
    let mut total_audio_secs = 0.0f64;
    let started = Instant::now();
    // Deliberately the *opposite* end of the scale from `listen_for_utterance`:
    // barge-in interrupts the robot mid-sentence, so a false positive is far
    // worse than a missed one, and there's no echo cancellation here — the
    // robot's own voice reaches the mic. Measured on room noise,
    // `VeryAggressive` is the only mode with a 0% false-speech rate (vs ~1%
    // for `Quality`); at ~50 frames/s even 1% would trip the 3-frame
    // debounce constantly and cut every answer short.
    let mut vad_gate = VadGate::new(VadMode::VeryAggressive);
    let mut barge_run = 0u32;
    let mut spoke = false;

    // Barge-in detection shares the same "N consecutive frames" debounce
    // idea as wake detection, guarding against a single spurious VAD frame
    // (e.g. the robot's own voice bleeding into the mic without echo
    // cancellation, which this v1 architecture doesn't implement) triggering
    // a false interrupt.
    macro_rules! check_barge_in {
        ($frame:expr) => {{
            let i16_frame = f32_to_i16_frame(&$frame);
            if vad_gate.is_speech(&i16_frame).unwrap_or(false) {
                barge_run += 1;
            } else {
                barge_run = 0;
            }
            if barge_run >= barge_in_debounce_frames {
                tracing::info!("barge-in detected, interrupting playback");
                playback.interrupt()?;
                drop(llm_rx);
                persist_assistant_message(db, conversation_id, &full_text, rag_sources).await?;
                return Ok(SpeakOutcome::BargeIn);
            }
        }};
    }

    loop {
        tokio::select! {
            piece = llm_rx.recv() => {
                match piece {
                    Some(Ok(text)) => {
                        full_text.push_str(&text);
                        if let Some(tx) = &deps.response_tx {
                            let _ = tx.send(text.clone());
                        }
                        for chunk_text in chunker.push(&text) {
                            if let Some(style) = style {
                                if !spoke {
                                    tracing::info!("generating voice... (speaking response)");
                                }
                                let samples = tts.synthesize(chunk_text, "en".to_string(), Arc::clone(style), 8, 1.05).await?;
                                total_audio_secs += samples.len() as f64 / tts.sample_rate as f64;
                                if !spoke {
                                    spoke = true;
                                    emit_state(deps, State::Speaking);
                                }
                                playback.enqueue(samples, tts.sample_rate as u32)?;
                            }
                        }
                    }
                    Some(Err(e)) => {
                        tracing::error!(error = %e, "generation error");
                        break;
                    }
                    None => break,
                }
            }
            frame = mic.recv() => {
                let frame = frame.ok_or(OrchestratorError::MicStreamClosed)?;
                check_barge_in!(frame);
            }
        }
    }
    tracing::info!(chars = full_text.len(), "response generated");

    if let Some(remaining) = chunker.flush() {
        if let Some(style) = style {
            let samples = tts.synthesize(remaining, "en".to_string(), Arc::clone(style), 8, 1.05).await?;
            total_audio_secs += samples.len() as f64 / tts.sample_rate as f64;
            if !spoke {
                emit_state(deps, State::Speaking);
            }
            playback.enqueue(samples, tts.sample_rate as u32)?;
        }
    }

    persist_assistant_message(db, conversation_id, &full_text, rag_sources).await?;
    tracing::info!("finishing playback...");

    // Wait for the queued audio to actually finish playing (approximated
    // from total enqueued duration vs. wall-clock elapsed since we started
    // enqueueing, rather than a true playback-drained signal from `audio`)
    // — still watching for barge-in during this tail window.
    loop {
        let elapsed = started.elapsed().as_secs_f64();
        let remaining = total_audio_secs - elapsed;
        if remaining <= 0.0 {
            tracing::info!("finished speaking, listening for wake word again");
            return Ok(SpeakOutcome::Completed);
        }
        tokio::select! {
            () = tokio::time::sleep(Duration::from_secs_f64(remaining)) => {
                tracing::info!("finished speaking, listening for wake word again");
                return Ok(SpeakOutcome::Completed);
            }
            frame = mic.recv() => {
                let frame = frame.ok_or(OrchestratorError::MicStreamClosed)?;
                check_barge_in!(frame);
            }
        }
    }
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
