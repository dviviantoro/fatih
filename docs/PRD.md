# PRD.md — Offline Voice Assistant Robot Platform

## 1. Vision

A voice-first assistant that lives entirely on-device (Jetson Orin Nano
Super), wakes on a configured wake phrase (this deployment's is "Roger";
retrainable/switchable per-deployment via `/config`'s wake-word model
picker — see `README.md`'s "Custom wake-word model" section), listens,
reasons over both general knowledge and a personal knowledge base,
and replies out loud — with
latency and naturalness close enough to a real conversation that the
turn-taking doesn't feel like using a walkie-talkie.

## 2. Target user

Single user (the builder), single device, personal/home use. No multi-user
auth, no multi-tenant concerns. Optimize for one person's voice, one room's
acoustics, and iterative tuning by that person.

## 3. Goals

- **G1 — Natural turn-taking.** Wake → acknowledge → listen → respond, with
  perceived latency dominated by "thinking," not by naive serial pipeline
  overhead. Streamed generation + streamed TTS is required, not a nice-to-have.
- **G2 — Grows smarter over time.** User can upload documents (notes, PDFs,
  manuals, etc.) and the assistant answers using them when relevant, and
  ignores them when the question is unrelated — no forced context stuffing.
- **G3 — Fully offline.** No dependency on internet connectivity or cloud
  APIs for the core loop (wake, ASR, LLM, TTS, RAG). Internet is only used
  once, offline, to train the custom wake-word model.
- **G4 — Controllable via a simple local UI.** No SSH-and-edit-a-file
  workflow for routine changes — system prompt, voice, idle timeout, and
  document management are all editable from a browser on the local network.
- **G5 — Robust to real-room conditions.** Filters ASR hallucinations
  (`[BLANK_AUDIO]`, `[click]`, etc.), tolerates background noise via VAD
  gating, and supports barge-in (interrupting the robot mid-sentence).

## 4. Non-goals (explicitly out of scope for v1)

- Multi-user voice recognition / speaker identification.
- Cloud fallback or hybrid online/offline operation.
- Mobile app or remote (off-LAN) access.
- Multi-language support beyond what Supertonic/whisper support
  out-of-the-box (no dedicated i18n UI work).
- Smart-home device control / actuator integration (may be a later phase,
  not v1).

## 5. Core features

### 5.1 Hands-free voice interaction
- Idle listening for wake phrase "fatih" (openWakeWord, or whisper-tiny +
  VAD gate + fuzzy match — see `architecture.md`).
- Audible acknowledgement ("yes bos" or similar, pre-rendered) on wake.
- Single-utterance shortcut: "fatih, what's the weather" works in one
  breath, not requiring a strict wake-then-pause pattern.
- Idle timeout: if wake is triggered but no usable speech follows within a
  configurable window (default 8–10s), silently return to idle (with a
  short earcon, not dead silence).
- Barge-in: user speaking while the robot is talking stops playback
  immediately and starts a new listening turn.

### 5.2 Text chat (non-voice)
- Browser-based chat UI, streamed token-by-token, for testing/dev and for
  situations where voice isn't convenient.

### 5.3 Knowledge ingestion (RAG)
- Upload documents (PDF, TXT, MD at minimum) via the UI.
- Ingestion pipeline: chunk → per-chunk NER + topic tags + summary (via
  LLM) → embed → store, plus a document-level summary/topic index.
- Retrieval router: cheap document-level relevance check first; only pull
  chunk-level context when the query actually matches known topics.
  Otherwise answer from general knowledge/system prompt, unpolluted by
  irrelevant retrieved text.
- Document management: list, view ingestion status, delete.

### 5.4 Configuration
- Edit system prompt.
- Choose Supertonic voice (from available voice list).
- Set idle timeout duration.
- Tune wake sensitivity/threshold (if exposed by the wake engine).
- View/manage ingested documents (subset of 5.3, surfaced in same page).

### 5.5 API & docs
- REST + WebSocket API backing all of the above.
- Swagger UI (`utoipa` + `utoipa-swagger-ui`) for interactive API docs and
  manual testing during development.

## 6. User stories

- As the user, I say "fatih" from across the room and hear an
  acknowledgement within a few hundred milliseconds, so I know it heard me.
- As the user, I ask a question and start hearing the first words of the
  answer well before the full answer has finished "thinking," so it feels
  like talking to someone, not querying a database.
- As the user, I upload a PDF manual for a device I own, then ask a
  question about that device and get an answer grounded in the manual —
  and when I ask an unrelated question afterward, the manual's content
  doesn't leak into or distort that answer.
- As the user, I can open a page on my laptop, tweak the system prompt or
  swap the voice, and have it take effect without SSHing into the Jetson.
- As the user, I can interrupt the robot mid-sentence by just talking, and
  it stops and listens instead of talking over me.

## 7. Success criteria (v1)

- Time-to-first-audio (wake → first spoken syllable of the ack) < 500ms.
- Time-to-first-response-audio (end of user utterance → first spoken
  syllable of the answer) targets a few hundred ms to ~1.5s on a 3–4B
  quantized model, not the 3–6s a fully serial pipeline would produce.
- False wake-word triggers rare enough not to be annoying in normal daily
  use in the room it's deployed in (tuned empirically post-deploy).
- RAG answers correctly decline to use irrelevant documents (verified via
  manual test set: N "in-domain" queries, N "out-of-domain" queries).
- Full loop (ingest a doc → ask about it → ask something unrelated → ask
  about it again) works without restarting the process.

## 8. Phased roadmap

- **Phase 0 (scaffold):** repo, DB, API skeleton, Swagger UI live.
- **Phase 1 (text pipeline):** ASR → LLM → TTS streaming works via
  browser text chat (no wake word yet).
- **Phase 2 (hands-free):** wake word + VAD + orchestrator state machine,
  full voice loop, barge-in, idle timeout.
- **Phase 3 (RAG):** ingestion pipeline, router, retrieval, doc management
  UI.
- **Phase 4 (polish/config):** system prompt editing, voice picker,
  threshold tuning UI, logging/observability.

## 9. Open assumptions (flag if wrong)

- Single Jetson Orin Nano Super device, no external GPU.
- LLM model in the 3B–4B parameter range, Q4_K_M or similar quantization,
  chosen for latency over maximum quality; upgradable later if headroom
  allows.
- Documents are primarily text-based (PDF/TXT/MD); scanned/image-heavy
  PDFs and OCR are out of scope unless explicitly requested later.
- Local network only — UI is bound to the LAN interface, no external
  exposure, no auth layer needed for v1 (single trusted user/network).
