# ui_architecture.md — Web UI Architecture

## 1. Approach

Server-rendered HTML + `htmx` + minimal vanilla JS, served directly by the
`axum` `api` crate. No separate frontend build step, no Node toolchain —
keeps the whole project in Rust per `CLAUDE.md` constraints. `htmx`
handles partial-page updates (config saves, document list refresh) without
a SPA framework; a small hand-written JS module handles the two things
htmx doesn't: WebSocket streaming for chat tokens and raw audio
capture/playback for hands-free mode.

Templating via `askama` (compile-time checked Rust templates) rendering
into `web/templates/`. Static assets (CSS, the small JS module) served
from `web/static/` via `axum`'s `ServeDir`.

## 2. Pages

### 2.1 `/` — Dashboard / status
- Current orchestrator state (idle / listening / speaking / etc.), polled
  or pushed via a lightweight status WebSocket.
- Quick links to Chat, Voice, Knowledge, Config.
- Recent conversation summary (last N turns).

### 2.2 `/chat` — Text chat
- Standard chat UI: message list + input box.
- Sends user message over `/ws/chat` WebSocket, receives streamed tokens
  and renders them incrementally (same underlying pipeline as voice, just
  text in/out instead of audio in/out — validates the LLM/RAG path without
  audio in the loop, useful for dev and for quiet-hours use).
- Shows which (if any) documents were used for RAG on a given answer
  (small "sources" expandable section under the response), for
  transparency and debugging the router.

### 2.3 `/voice` — Hands-free mode
- Large state indicator (idle / listening / thinking / speaking) — visual
  mirror of the orchestrator state machine, useful since you can't always
  tell what a robot is "doing" from audio alone.
- Live transcript display of what was heard (post noise-tag-filter) and
  what's being spoken, for visibility while testing/tuning.
- Mic capture via browser `MediaRecorder`/`AudioWorklet`, streamed as
  binary frames over `/ws/voice`; playback of returned audio chunks via
  `AudioContext`, in order, as they arrive.
- Note: this page is for *testing the loop from a browser*. On the actual
  robot deployment, the same orchestrator loop runs directly against the
  Jetson's physical mic/speaker via `cpal` — the browser page is a second,
  optional client onto the same backend, not the only way to interact.

### 2.4 `/knowledge` — Document upload & management
- Drag-and-drop upload (PDF/TXT/MD).
- Table of ingested documents: name, status (`pending` / `processing` /
  `ready` / `failed`), chunk count, uploaded date, generated document-level
  summary (expandable), topics (as tags).
- Delete action per document (cascades to its chunks/embeddings).
- Ingestion status updates live via htmx polling (`hx-trigger="every 2s"`)
  against `GET /api/documents` while any document is `processing`.

### 2.5 `/config` — Configuration
- System prompt: multiline textarea, save button.
- Voice picker: dropdown populated from `GET /api/voices`, with a
  "preview" button that synthesizes a short sample phrase in the selected
  voice.
- Idle timeout: numeric input (seconds).
- Wake threshold: slider (if exposed by the wake engine), with a live
  "last N wake scores" mini-chart for tuning feedback (optional, nice to
  have — skip if time-constrained).
- RAG similarity threshold: slider, with helper text explaining the
  effect (higher = more conservative, will skip RAG more often).
- All fields save via a single form `hx-post`'d to `PUT /api/config`, no
  restart required (per `architecture.md` §8).

## 3. WebSocket protocols

### 3.1 `/ws/chat`

Client → server:
```json
{ "type": "user_message", "text": "..." }
```

Server → client (streamed):
```json
{ "type": "token", "text": "..." }
{ "type": "sources", "documents": [{"id": "...", "title": "..."}] }
{ "type": "done" }
```

### 3.2 `/ws/voice`

Client → server: binary frames of raw PCM audio (16kHz mono, matching
whisper's expected input), sent continuously while the browser mic is
open.

Server → client:
```json
{ "type": "state", "value": "idle|listening|transcribing|generating|speaking" }
{ "type": "transcript", "text": "..." }
```
followed by binary frames of synthesized PCM audio for playback, tagged
with a preceding JSON frame per chunk:
```json
{ "type": "audio_chunk_start", "seq": 3 }
```
(binary audio bytes follow immediately on the same connection)
```json
{ "type": "audio_chunk_end", "seq": 3 }
```

### 3.3 `/ws/status` (dashboard)

Server → client only, pushes orchestrator state transitions for the `/`
dashboard's live indicator. Same `state` message shape as §3.2.

## 4. Component/styling notes

- Minimal, utilitarian styling — this is a personal tool, not a product.
  Plain CSS (no framework dependency), system font stack, dark-mode via
  `prefers-color-scheme` media query since it'll likely run late at night
  next to the robot.
- State indicator on `/voice` and `/` should be unmistakable at a glance
  (color + label, not color alone) — e.g. gray "idle", blue "listening",
  amber "thinking", green "speaking".

## 5. Auth

None for v1 per `PRD.md` §9 assumptions (LAN-only, single trusted user).
If the API/UI is ever exposed beyond LAN, revisit this before doing so —
flag explicitly rather than silently shipping without auth in that case.
