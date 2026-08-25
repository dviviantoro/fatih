use std::sync::Arc;

use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use db::MessageRole;
use llm::GenerationConfig;
use serde::Deserialize;
use tokio::sync::mpsc;

use crate::routes::chat::{build_chat_messages, persist_sources, route_and_retrieve};
use crate::state::AppState;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientChatMessage {
    UserMessage { text: String },
}

pub async fn ws_chat(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_chat(socket, state))
}

async fn handle_chat(mut socket: WebSocket, state: AppState) {
    let mut conversation_id: Option<String> = None;

    while let Some(Ok(WsMessage::Text(text))) = socket.recv().await {
        let Ok(ClientChatMessage::UserMessage { text: user_text }) =
            serde_json::from_str::<ClientChatMessage>(&text)
        else {
            continue;
        };

        let conv_id = match &conversation_id {
            Some(id) => id.clone(),
            None => match state.db.create_conversation("text").await {
                Ok(id) => {
                    conversation_id = Some(id.clone());
                    id
                }
                Err(e) => {
                    tracing::error!("failed to create conversation: {e}");
                    break;
                }
            },
        };

        // Same stage stamps as the voice path's `TurnTiming`, but for the
        // typed path — this is where RAG cost can actually be attributed,
        // since a browser can drive it without a microphone.
        let turn_start = std::time::Instant::now();
        // One config read for the whole turn, threaded into everything that
        // needs it. It used to be read four separate times per typed turn
        // (and six on voice), each a `spawn_blocking` + process-wide DB mutex
        // + full-table scan. That was noise against a 1.5s prefill; with KV
        // prefix reuse cutting time-to-first-token to ~70ms it is not.
        //
        // Still read fresh *per turn*, not cached across turns — `/config`
        // edits are documented to take effect on the next turn with no restart.
        let config = match state.db.get_config().await {
            Ok(c) => c,
            Err(e) => {
                tracing::error!(error = %e, "failed to load config; skipping turn");
                break;
            }
        };
        let rag_context = route_and_retrieve(&state, &config, &user_text).await;
        let retrieval_ms = turn_start.elapsed().as_millis() as u64;
        // Falls back to the built-in defaults rather than dropping the turn:
        // a config read failing is no reason to refuse to answer.
        let gen_config = GenerationConfig::tuned(
            config.llm_max_tokens as i32,
            config.llm_temperature as f32,
            config.llm_top_p as f32,
        );

        let chat_messages = match build_chat_messages(
            &state,
            &config,
            &conv_id,
            &user_text,
            &rag_context,
            gen_config.max_tokens,
        )
        .await
        {
            Ok(m) => m,
            Err(e) => {
                tracing::error!("failed to build chat messages: {e}");
                break;
            }
        };
        let prompt_built_ms = turn_start.elapsed().as_millis() as u64;

        if let Err(e) = state
            .db
            .create_message(
                &conv_id,
                MessageRole::User,
                user_text,
                None,
                rag_context.used_rag(),
            )
            .await
        {
            tracing::error!("failed to persist user message: {e}");
        }

        let backend = crate::routes::chat::current_backend(&config);
        let mut rx = match state
            .llm
            .generate_chat_stream(&backend, &chat_messages, gen_config)
        {
            Ok(rx) => rx,
            Err(e) => {
                tracing::error!("failed to start generation: {e}");
                continue;
            }
        };

        let mut full_text = String::new();
        let mut first_token_logged = false;
        while let Some(chunk) = rx.recv().await {
            match chunk {
                Ok(piece) => {
                    if !first_token_logged {
                        first_token_logged = true;
                        tracing::info!(
                            target: "turn_timing",
                            retrieval_ms,
                            prompt_ms = prompt_built_ms,
                            first_token_ms = turn_start.elapsed().as_millis() as u64,
                            used_rag = rag_context.used_rag(),
                            "chat turn latency (stamps from message received)"
                        );
                    }
                    full_text.push_str(&piece);
                    let frame = serde_json::json!({"type": "token", "text": piece});
                    if socket
                        .send(WsMessage::Text(frame.to_string().into()))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                Err(e) => {
                    tracing::error!("generation error: {e}");
                    break;
                }
            }
        }

        match state
            .db
            .create_message(
                &conv_id,
                MessageRole::Assistant,
                full_text,
                None,
                rag_context.used_rag(),
            )
            .await
        {
            Ok(assistant_message) => {
                if let Err(e) =
                    persist_sources(&state, &assistant_message.id, &rag_context.sources).await
                {
                    tracing::error!("failed to persist message sources: {e}");
                }
            }
            Err(e) => tracing::error!("failed to persist assistant message: {e}"),
        }

        let documents: Vec<_> = {
            let mut seen = std::collections::HashSet::new();
            rag_context
                .sources
                .iter()
                .filter(|s| seen.insert(s.document_id.clone()))
                .map(|s| serde_json::json!({"id": s.document_id, "title": s.document_title}))
                .collect()
        };
        let sources = serde_json::json!({"type": "sources", "documents": documents});
        if socket
            .send(WsMessage::Text(sources.to_string().into()))
            .await
            .is_err()
        {
            return;
        }
        let done = serde_json::json!({"type": "done"});
        if socket
            .send(WsMessage::Text(done.to_string().into()))
            .await
            .is_err()
        {
            return;
        }
    }
}

/// Client -> server control messages for the continuous `/ws/voice`
/// session: the browser streams raw PCM continuously between `StartSession`
/// and `StopSession` (no more push-to-talk) — the server runs the exact
/// same wake-word/VAD state machine as the physical hands-free loop
/// (`orchestrator::run_with`), just sourced from/sinked to this WebSocket
/// instead of `cpal`.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientVoiceMessage {
    StartSession,
    StopSession,
}

/// Outgoing `/ws/voice` events, funneled through one channel so a single
/// task owns the WebSocket's write half (required — `SplitSink::send` takes
/// `&mut self`) while the orchestrator session, its state broadcast, and its
/// transcript channel all produce events concurrently.
enum OutgoingVoiceEvent {
    State(&'static str),
    Transcript(String),
    ResponseToken(String),
    AudioChunk {
        seq: u32,
        sample_rate: u32,
        samples: Vec<f32>,
    },
    /// A problem the client should show, but that doesn't close the
    /// connection (e.g. `/ptt` with no physical speaker attached).
    Error(String),
    /// Barge-in: drop any audio the client has buffered and stop playing.
    /// Without this the browser would keep playing a reply the server has
    /// already abandoned.
    Interrupt,
}

struct WsPlaybackSink {
    tx: mpsc::UnboundedSender<OutgoingVoiceEvent>,
    seq: std::sync::atomic::AtomicU32,
}

impl orchestrator::PlaybackSink for WsPlaybackSink {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), orchestrator::OrchestratorError> {
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.tx
            .send(OutgoingVoiceEvent::AudioChunk { seq, sample_rate, samples })
            .map_err(|_| orchestrator::OrchestratorError::SessionClosed)
    }
    fn interrupt(&self) {
        // A closed channel just means the session already ended.
        let _ = self.tx.send(OutgoingVoiceEvent::Interrupt);
    }
}

struct WsFrameSource {
    rx: mpsc::UnboundedReceiver<Vec<f32>>,
}

impl orchestrator::FrameSource for WsFrameSource {
    async fn recv(&mut self) -> Option<Vec<f32>> {
        self.rx.recv().await
    }
}

pub async fn ws_voice(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_voice(socket, state))
}

/// One browser session's worth of background tasks — torn down on
/// `StopSession` or socket close.
struct VoiceSession {
    frame_tx: mpsc::UnboundedSender<Vec<f32>>,
    pcm_buffer: Vec<f32>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl VoiceSession {
    /// Re-chunks incoming samples into exactly `vad::FRAME_SAMPLES`-length
    /// frames before forwarding — every consumer in `orchestrator`
    /// (wake-word scoring, VAD) requires that exact, fixed frame size,
    /// matching what `audio::MicStream` guarantees for the physical mic.
    fn push_audio(&mut self, incoming: &[f32]) {
        self.pcm_buffer.extend_from_slice(incoming);
        while self.pcm_buffer.len() >= vad::FRAME_SAMPLES {
            let frame: Vec<f32> = self.pcm_buffer.drain(0..vad::FRAME_SAMPLES).collect();
            let _ = self.frame_tx.send(frame);
        }
    }

    fn stop(self) {
        for task in self.tasks {
            task.abort();
        }
    }
}

fn start_voice_session(state: AppState, out_tx: mpsc::UnboundedSender<OutgoingVoiceEvent>) -> VoiceSession {
    let (frame_tx, frame_rx) = mpsc::unbounded_channel::<Vec<f32>>();
    let (transcript_tx, mut transcript_rx) = mpsc::unbounded_channel::<String>();
    let (response_tx, mut response_rx) = mpsc::unbounded_channel::<String>();
    let (status_tx, mut status_rx) = tokio::sync::broadcast::channel::<orchestrator::State>(16);

    let mic = WsFrameSource { rx: frame_rx };
    let playback = WsPlaybackSink {
        tx: out_tx.clone(),
        seq: std::sync::atomic::AtomicU32::new(0),
    };

    let deps = orchestrator::OrchestratorDeps {
        db: state.db.clone(),
        llm: Arc::clone(&state.llm),
        asr: Arc::clone(&state.asr),
        tts: Arc::clone(&state.tts),
        voice_styles: Arc::clone(&state.voice_styles),
        embedder: Arc::clone(&state.embedder),
        rag_index: Arc::clone(&state.rag_index),
        wakeword_paths: state.wakeword_paths.clone(),
        wakeword_on_gpu: state.wakeword_on_gpu,
        mcu: state.mcu.clone(),
        wake_debounce_frames: 2,
        status_tx: Some(status_tx),
        transcript_tx: Some(transcript_tx),
        response_tx: Some(response_tx),
    };

    let orchestrator_task = tokio::spawn(async move {
        if let Err(e) = orchestrator::run_with(deps, mic, playback).await {
            tracing::info!(error = %e, "voice session orchestrator ended");
        }
    });

    let status_out_tx = out_tx.clone();
    let status_task = tokio::spawn(async move {
        while let Ok(s) = status_rx.recv().await {
            if status_out_tx
                .send(OutgoingVoiceEvent::State(orchestrator_state_label(s)))
                .is_err()
            {
                break;
            }
        }
    });

    let transcript_out_tx = out_tx.clone();
    let transcript_task = tokio::spawn(async move {
        while let Some(t) = transcript_rx.recv().await {
            if transcript_out_tx.send(OutgoingVoiceEvent::Transcript(t)).is_err() {
                break;
            }
        }
    });

    let response_out_tx = out_tx.clone();
    let response_task = tokio::spawn(async move {
        while let Some(t) = response_rx.recv().await {
            if response_out_tx.send(OutgoingVoiceEvent::ResponseToken(t)).is_err() {
                break;
            }
        }
    });

    VoiceSession {
        frame_tx,
        pcm_buffer: Vec::new(),
        tasks: vec![orchestrator_task, status_task, transcript_task, response_task],
    }
}

async fn run_voice_writer(
    mut ws_tx: futures_util::stream::SplitSink<WebSocket, WsMessage>,
    mut rx: mpsc::UnboundedReceiver<OutgoingVoiceEvent>,
) {
    use futures_util::SinkExt;

    while let Some(event) = rx.recv().await {
        let ok = match event {
            OutgoingVoiceEvent::State(value) => {
                let msg = serde_json::json!({"type": "state", "value": value});
                ws_tx.send(WsMessage::Text(msg.to_string().into())).await.is_ok()
            }
            OutgoingVoiceEvent::Transcript(text) => {
                let msg = serde_json::json!({"type": "transcript", "text": text});
                ws_tx.send(WsMessage::Text(msg.to_string().into())).await.is_ok()
            }
            OutgoingVoiceEvent::ResponseToken(text) => {
                let msg = serde_json::json!({"type": "response_token", "text": text});
                ws_tx.send(WsMessage::Text(msg.to_string().into())).await.is_ok()
            }
            OutgoingVoiceEvent::AudioChunk { seq, sample_rate, samples } => {
                let start = serde_json::json!({
                    "type": "audio_chunk_start",
                    "seq": seq,
                    "sample_rate": sample_rate
                });
                if ws_tx.send(WsMessage::Text(start.to_string().into())).await.is_err() {
                    break;
                }
                let mut bytes = Vec::with_capacity(samples.len() * 4);
                for s in &samples {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                if ws_tx.send(WsMessage::Binary(bytes.into())).await.is_err() {
                    break;
                }
                let end = serde_json::json!({"type": "audio_chunk_end", "seq": seq});
                ws_tx.send(WsMessage::Text(end.to_string().into())).await.is_ok()
            }
            OutgoingVoiceEvent::Error(message) => {
                let msg = serde_json::json!({"type": "error", "message": message});
                ws_tx.send(WsMessage::Text(msg.to_string().into())).await.is_ok()
            }
            OutgoingVoiceEvent::Interrupt => {
                let msg = serde_json::json!({"type": "interrupt"});
                ws_tx.send(WsMessage::Text(msg.to_string().into())).await.is_ok()
            }
        };
        if !ok {
            break;
        }
    }
}

async fn handle_voice(socket: WebSocket, state: AppState) {
    use futures_util::StreamExt;

    let (ws_tx, mut ws_rx) = socket.split();
    let (out_tx, out_rx) = mpsc::unbounded_channel::<OutgoingVoiceEvent>();
    let writer_task = tokio::spawn(run_voice_writer(ws_tx, out_rx));

    let _ = out_tx.send(OutgoingVoiceEvent::State("idle"));

    let mut session: Option<VoiceSession> = None;

    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            WsMessage::Binary(bytes) => {
                if let Some(s) = &mut session {
                    let samples: Vec<f32> = bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    s.push_audio(&samples);
                }
            }
            WsMessage::Text(text) => match serde_json::from_str::<ClientVoiceMessage>(&text) {
                Ok(ClientVoiceMessage::StartSession) => {
                    if session.is_none() {
                        session = Some(start_voice_session(state.clone(), out_tx.clone()));
                    }
                }
                Ok(ClientVoiceMessage::StopSession) => {
                    if let Some(s) = session.take() {
                        s.stop();
                    }
                    let _ = out_tx.send(OutgoingVoiceEvent::State("idle"));
                }
                Err(_) => {}
            },
            WsMessage::Close(_) => break,
            _ => {}
        }
    }

    if let Some(s) = session.take() {
        s.stop();
    }
    writer_task.abort();
}

/// Client -> server control messages for `/ws/ptt`: the phone-mic
/// push-to-talk page. Unlike `/ws/voice`'s continuous stream, audio only
/// flows between `Press` and `Release` — holding the button *is* the wake
/// signal, so there's no wake-word/VAD state machine on this path at all;
/// see `orchestrator::handle_ptt_turn`.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientPttMessage {
    Press,
    Release,
}

pub async fn ws_ptt(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ptt(socket, state))
}

/// Drives one `/ws/ptt` connection: buffers raw PCM between `Press` and
/// `Release`, then runs one `orchestrator::handle_ptt_turn` per release —
/// reusing `OutgoingVoiceEvent`/`run_voice_writer` from `/ws/voice` for live
/// state/transcript/response events, but with its own simple
/// press/release-driven loop instead of `orchestrator::run_with`'s wake-word
/// state machine (there is no wake word or VAD end-of-utterance detection to
/// run here — the button already delimits the utterance).
///
/// Unlike `/ws/voice`, the reply audio does *not* come back over this
/// WebSocket: the phone supplies the mic, but the reply is enqueued onto
/// `state.physical_playback` — the same physical USB speaker the robot's own
/// hands-free loop uses — so "mic on the phone" doesn't also mean "speaker
/// on the phone".
async fn handle_ptt(socket: WebSocket, state: AppState) {
    use futures_util::StreamExt;

    let (ws_tx, mut ws_rx) = socket.split();
    let (out_tx, out_rx) = mpsc::unbounded_channel::<OutgoingVoiceEvent>();
    let writer_task = tokio::spawn(run_voice_writer(ws_tx, out_rx));

    let _ = out_tx.send(OutgoingVoiceEvent::State("idle"));

    let Some(playback) = state.physical_playback.clone() else {
        let _ = out_tx.send(OutgoingVoiceEvent::Error(
            "No physical speaker is available on the server, so there's nowhere for the robot's \
             reply to play. Attach a USB speaker and restart the server to use the phone mic."
                .to_string(),
        ));
        // Keep the socket open (rather than closing outright) so the error
        // banner has time to reach the client before the connection drops.
        while ws_rx.next().await.is_some() {}
        writer_task.abort();
        return;
    };

    let (transcript_tx, mut transcript_rx) = mpsc::unbounded_channel::<String>();
    let (response_tx, mut response_rx) = mpsc::unbounded_channel::<String>();
    let (status_tx, mut status_rx) = tokio::sync::broadcast::channel::<orchestrator::State>(16);

    let transcript_out_tx = out_tx.clone();
    let transcript_task = tokio::spawn(async move {
        while let Some(t) = transcript_rx.recv().await {
            if transcript_out_tx.send(OutgoingVoiceEvent::Transcript(t)).is_err() {
                break;
            }
        }
    });
    let response_out_tx = out_tx.clone();
    let response_task = tokio::spawn(async move {
        while let Some(t) = response_rx.recv().await {
            if response_out_tx.send(OutgoingVoiceEvent::ResponseToken(t)).is_err() {
                break;
            }
        }
    });
    let status_out_tx = out_tx.clone();
    let status_task = tokio::spawn(async move {
        while let Ok(s) = status_rx.recv().await {
            if status_out_tx
                .send(OutgoingVoiceEvent::State(orchestrator_state_label(s)))
                .is_err()
            {
                break;
            }
        }
    });

    let deps = orchestrator::OrchestratorDeps {
        db: state.db.clone(),
        llm: Arc::clone(&state.llm),
        asr: Arc::clone(&state.asr),
        tts: Arc::clone(&state.tts),
        voice_styles: Arc::clone(&state.voice_styles),
        embedder: Arc::clone(&state.embedder),
        rag_index: Arc::clone(&state.rag_index),
        wakeword_paths: state.wakeword_paths.clone(),
        wakeword_on_gpu: state.wakeword_on_gpu,
        mcu: state.mcu.clone(),
        // Unused on this path (no wait_for_wake/listen_for_utterance call
        // ever happens here) but required to construct `OrchestratorDeps`.
        wake_debounce_frames: 2,
        status_tx: Some(status_tx),
        transcript_tx: Some(transcript_tx),
        response_tx: Some(response_tx),
    };

    let mut conversation_id: Option<String> = None;
    let mut recording = false;
    let mut pcm_buffer: Vec<f32> = Vec::new();

    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            WsMessage::Binary(bytes) => {
                if recording {
                    pcm_buffer.extend(
                        bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            WsMessage::Text(text) => match serde_json::from_str::<ClientPttMessage>(&text) {
                Ok(ClientPttMessage::Press) => {
                    recording = true;
                    pcm_buffer.clear();
                }
                Ok(ClientPttMessage::Release) => {
                    recording = false;
                    let samples = std::mem::take(&mut pcm_buffer);
                    let pcm16: Vec<i16> = samples
                        .iter()
                        .map(|&s| (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
                        .collect();
                    if let Err(e) = orchestrator::handle_ptt_turn(
                        &deps,
                        &playback,
                        pcm16,
                        &mut conversation_id,
                    )
                    .await
                    {
                        tracing::error!(error = %e, "push-to-talk turn failed");
                        let _ = out_tx.send(OutgoingVoiceEvent::State("idle"));
                    }
                }
                Err(_) => {}
            },
            WsMessage::Close(_) => break,
            _ => {}
        }
    }

    transcript_task.abort();
    response_task.abort();
    status_task.abort();
    writer_task.abort();
}

pub async fn ws_status(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_status(socket, state))
}

fn orchestrator_state_label(state: orchestrator::State) -> &'static str {
    match state {
        orchestrator::State::IdleListening => "idle",
        orchestrator::State::Ack => "listening",
        orchestrator::State::Listening => "listening",
        orchestrator::State::Transcribing => "transcribing",
        orchestrator::State::Routing | orchestrator::State::Generating => "generating",
        orchestrator::State::Speaking => "speaking",
    }
}

/// Like [`orchestrator_state_label`] but keeps `Routing` (RAG document
/// lookup) distinct from `Generating` (LLM token generation) instead of
/// collapsing both to "generating" — the `/headless` activity panel is
/// specifically meant to show "looking for docs" as its own step, which the
/// coarser label can't express. Kept separate from
/// `orchestrator_state_label` rather than changing it in place, since that
/// one still backs `/ws/voice`, `/ws/ptt` and `/ws/status`, none of which
/// need (or asked for) the extra granularity.
fn orchestrator_activity_label(state: orchestrator::State) -> &'static str {
    match state {
        orchestrator::State::IdleListening => "idle",
        orchestrator::State::Ack => "ack",
        orchestrator::State::Listening => "listening",
        orchestrator::State::Transcribing => "transcribing",
        orchestrator::State::Routing => "routing",
        orchestrator::State::Generating => "thinking",
        orchestrator::State::Speaking => "speaking",
    }
}

async fn send_state(socket: &mut WebSocket, value: &str) -> bool {
    let msg = serde_json::json!({"type": "state", "value": value});
    socket.send(WsMessage::Text(msg.to_string().into())).await.is_ok()
}

/// Read-only view of the *physical* hands-free loop (USB mic + speaker) for
/// the `/headless` page: state changes, what it heard, and its reply tokens.
/// Endpoint path (`/ws/handsfree`) and the `AppState`/`HandsFreeStatus`
/// naming stay as-is — only the page that consumes this changed name/UI.
///
/// Unlike `/ws/voice` this starts nothing and streams no audio — the physical
/// loop runs for the whole life of the process, independent of whether any
/// browser is watching, so this is purely an observer. That's what makes it
/// safe to open in several tabs at once.
pub async fn ws_handsfree(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_handsfree(socket, state))
}

async fn handle_handsfree(socket: WebSocket, state: AppState) {
    use futures_util::{SinkExt, StreamExt};

    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut status_rx = state.orchestrator_status.subscribe();
    let mut transcript_rx = state.handsfree_transcript.subscribe();
    let mut response_rx = state.handsfree_response.subscribe();

    let initial = serde_json::json!({
        "type": "status",
        "running": state.handsfree.is_running(),
        "error": state.handsfree.error(),
        "input_device": state.handsfree.input_device,
    });
    if ws_tx
        .send(WsMessage::Text(initial.to_string().into()))
        .await
        .is_err()
    {
        return;
    }

    loop {
        let frame = tokio::select! {
            state_change = status_rx.recv() => match state_change {
                Ok(s) => serde_json::json!({
                    "type": "state",
                    "value": orchestrator_activity_label(s)
                }),
                // `Lagged` just means this tab fell behind a burst; keep going.
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            },
            transcript = transcript_rx.recv() => match transcript {
                Ok(text) => serde_json::json!({"type": "transcript", "text": text}),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            },
            token = response_rx.recv() => match token {
                Ok(text) => serde_json::json!({"type": "response_token", "text": text}),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            },
            incoming = ws_rx.next() => {
                // The client never sends anything meaningful; this arm exists
                // so a closed socket ends the task instead of leaking it.
                match incoming {
                    Some(Ok(WsMessage::Close(_))) | None | Some(Err(_)) => break,
                    _ => continue,
                }
            }
        };

        if ws_tx
            .send(WsMessage::Text(frame.to_string().into()))
            .await
            .is_err()
        {
            break;
        }
    }
}

async fn handle_status(mut socket: WebSocket, state: AppState) {
    let mut rx = state.orchestrator_status.subscribe();
    if !send_state(&mut socket, "idle").await {
        return;
    }
    while let Ok(orch_state) = rx.recv().await {
        if !send_state(&mut socket, orchestrator_state_label(orch_state)).await {
            return;
        }
    }
}
