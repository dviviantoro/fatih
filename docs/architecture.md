# architecture.md — System Architecture

## 1. Component overview

| Crate | Responsibility |
|---|---|
| `wakeword` | Runs openWakeWord ONNX graphs (backbone + custom "fatih" head) over rolling mic buffer, emits wake events above threshold |
| `vad` | webrtc-vad gate; segments continuous audio into speech/silence, used both standalone (pre-whisper gating) and inside the listening phase (end-of-utterance detection) |
| `asr` | whisper-rs wrapper; transcribes segmented audio; applies noise-tag filter before returning text |
| `llm` | llama-cpp-2 wrapper; streams tokens for a given prompt + context |
| `tts` | Supertonic ONNX wrapper; synthesizes PCM audio per text chunk; exposes selectable voice |
| `rag` | Ingestion (chunk/NER/topic/summary/embed), router (document-level relevance check), retrieval (chunk-level search) |
| `audio` | cpal mic capture + speaker playback; playback queue with interrupt/flush support (barge-in) |
| `orchestrator` | The state machine (§3) tying wake → listen → transcribe → route → generate → speak together |
| `db` | SQLite access layer (see `database_schema.md`) |
| `api` | axum HTTP + WebSocket server, Swagger UI, static file serving for `web/` |

## 2. Hardware target

Jetson Orin Nano Super (67 TOPS mode). Practical implications:

- GPU is shared across whisper.cpp, llama.cpp, and any ONNX models run
  with the CUDA execution provider — avoid unnecessary GPU contention.
  Wake-word and embedding ONNX models are small enough to run on CPU
  without hurting latency; reserve GPU for whisper.cpp and llama.cpp.
- Prefer quantized models throughout: LLM at Q4_K_M (3B–4B class),
  whisper at `tiny`/`base` for the wake/VAD-gate pass and `small` (or
  `base`, tune empirically) for the real command transcription.
- Thermal/power mode matters — document the expected `nvpmodel`/`jetson_clocks`
  setting in the README once tuned; not part of this doc's scope.

## 3. Interaction state machine

```
IDLE_LISTENING
  → (wake phrase detected, score > threshold)
ACK
  → (play pre-rendered "yes bos" clip)
LISTENING
  → (VAD-gated recording; idle timeout timer running)
  → (timeout, no usable speech) → IDLE_LISTENING (play short earcon)
  → (speech captured, VAD detects end-of-utterance)
TRANSCRIBING
  → (whisper-rs on captured audio; noise-tag filter applied)
  → (filtered result empty) → IDLE_LISTENING (or re-prompt, configurable)
ROUTING
  → (RAG router: does this query match any ingested document's topic index?)
GENERATING
  → (llama.cpp streaming tokens; sentence-chunker splits on boundaries;
     each complete chunk is hd off to TTS immediately — see §5)
SPEAKING
  → (Supertonic synthesizes + cpal plays chunks in order, overlapped with
     ongoing generation)
  → (barge-in: VAD detects user speech during SPEAKING) → flush all
     in-flight channels, stop playback, transition to LISTENING
  → (playback of final chunk completes, generation stream ended)
IDLE_LISTENING
```

Implementation note: this is one long-lived async task in `orchestrator`
holding an enum `State`, driven by events from `wakeword`, `vad`, `asr`,
`llm`, and `tts` arriving on channels. Avoid a polling loop; use
`tokio::select!` over the relevant channels/timers per state.

## 4. Wake-word detection

Two acceptable implementations (see project history — openWakeWord chosen):

- **openWakeWord path (chosen):** rolling mic buffer → melspectrogram
  ONNX → embedding ONNX → custom "fatih" classifier ONNX (all via `ort`,
  CPU execution provider) → score per ~80ms hop → debounce (require
  threshold for 2 consecutive frames) → wake event.
- **Whisper-as-wake-word (fallback/alternative, documented for context):**
  VAD gate → whisper-tiny transcribe on speech segments → fuzzy match
  (Levenshtein ≤2 or phonetic hash) against "fatih" + known mishearings →
  wake event. More GPU contention, enables single-utterance wake+command,
  documented in case openWakeWord's false-accept rate proves too high in
  practice and a fallback/hybrid is needed.

Custom wake-word model training is an **offline, one-time step**, not part
of the running system — see `scripts/train_wakeword.py` (Python, in a
dedicated `scripts/.venv`; synthesizes training clips via this project's
own Supertonic TTS, extracts features via the pip `openwakeword` package's
`AudioFeatures` pointed at this repo's own shared ONNX assets for numerical
parity, trains a small PyTorch classifier head, exports to ONNX), producing
a classifier head consumed by the Rust `wakeword` crate. Triggerable from
`/config`'s "Train a new wake word" field — `api::wakeword_train` runs it
as a background job (same "kick off, return immediately, poll for status"
shape as document ingestion) and streams stage/percent/message progress
to the UI. Trained models accumulate on disk (never deleted automatically)
and are discoverable via `api::wakeword_models::list_models`
(`GET /api/wakeword/models`, scans `models/wakeword/*.onnx`), which backs
`/config`'s "Active wake word" dropdown — so switching back to a
previously-trained phrase never needs retraining. The produced `.onnx` is
NOT hot-loaded — model paths aren't hot-reloadable (CLAUDE.md) —
"Activate" (`POST /api/wakeword/activate`) only writes `config.toml`'s
`wakeword_classifier_filename` (a targeted line replace, not a full
TOML reserialize, to preserve comments) and syncs `AppConfig.wake_phrase`
to match; a human still restarts `robot-server` to actually load it.

## 5. Streaming LLM → TTS pipeline (critical path for naturalness)

Four concurrently running stages connected by ordered `mpsc` channels so
generation, synthesis, and playback overlap in time:

```
[llm: token stream]  -->  [chunker: sentence-boundary buffer]  -->
[tts: synthesize per chunk]  -->  [audio: play in order]
```

**Chunking rules** (see prior discussion, encode exactly this in
`tts::chunker`):
- Primary split on sentence-enders (`. ! ? \n`).
- Guard against false splits: don't split on `.` if preceded by a digit
  (decimals) or the preceding token is a known abbreviation, or followed
  immediately by a lowercase letter.
- Fallback split on comma if buffered text exceeds ~25–35 words without a
  sentence-ender (caps worst-case time-to-first-audio on run-on output).
- Minimum chunk length ~3 words — merge short fragments into the next
  chunk rather than synthesizing a tiny, prosody-poor clip.
- Flush whatever remains, unconditionally, when the LLM stream ends.

**Ordering guarantee:** each channel has exactly one consumer, so chunk N's
audio cannot play before chunk N-1's even if synthesis for N finishes
first — no explicit sequence numbers needed as long as this single-consumer
property holds.

**Barge-in:** a shared `CancellationToken` (or a broadcast channel) is
checked/triggered by `orchestrator` when VAD detects user speech during
`SPEAKING`. On trigger: drop all buffered chunks in every channel, stop
`cpal` playback immediately, transition state.

## 6. RAG pipeline

### 6.1 Ingestion (triggered on upload, async job)

1. Extract text (PDF/TXT/MD parsers).
2. Chunk (`rag::chunk_text`): fixed-window with overlap by default (~500
   tokens, ~50 token overlap), but Q&A/FAQ-formatted text (detected by a
   repeating "Q:" marker, `MIN_QA_ENTRIES` occurrences or more) is instead
   split one chunk per entry, ignoring the word cap entirely. Grouping
   several short Q&A entries per chunk (even under the word cap) was tried
   first and still diluted each chunk's embedding enough to break
   retrieval — a query about one entry's specific topic no longer matched
   well once 8-9 unrelated entries' text shared the same embedding. See
   `crates/rag/src/text.rs`'s module for the full story (a real ingested
   document's own header literally said its entries were meant to be
   split "per chunk," but PDF extraction dropped the `---` separators it
   described — `Q:`/`A:` markers survive extraction and are used instead).
3. Per chunk, one LLM call producing structured JSON: `entities[]`,
   `topics[]` (2–3 tags), `summary` (1–2 sentences). Prompt the LLM to
   return JSON only (see prompt template in `rag` crate).
4. Embed each chunk (or its summary) via the ONNX embedding model.
5. Also produce one **document-level** summary + topic list (LLM call over
   the concatenation of chunk summaries, not the raw full text).
6. Persist chunk rows + document row (see `database_schema.md`).

### 6.2 Retrieval routing (per query, at RUNTIME during ROUTING state)

1. Embed the user's query.
2. Compare against **document-level** topic/summary embeddings first
   (cheap). If nothing clears a similarity threshold (configurable,
   default ~0.55–0.6 cosine — tune empirically), skip RAG entirely; the
   LLM answers from system prompt + conversation history alone.
3. If one or more documents match, do chunk-level retrieval within those
   documents only (top-k cosine similarity, k configurable, default 4),
   optionally reranked by entity/keyword overlap using the stored NER
   metadata.
4. Inject only the retrieved chunks into the LLM prompt as context, with
   clear delimiters and an instruction to ignore them if not relevant to
   the actual question (defense in depth beyond the router itself).

### 6.3 Vector search implementation

Start with brute-force cosine similarity in memory (`ndarray`, small
corpus — this is a single-user personal knowledge base, likely hundreds to
low thousands of chunks, not millions). Load embeddings into memory at
startup from SQLite; recompute only on ingest/delete. Revisit `hnsw_rs` or
`usearch` only if corpus size and latency actually demand it.

## 7. ASR noise-tag filtering

Applied immediately after every whisper-rs call, before the transcript is
used for wake-word fuzzy matching or LLM input:

- Strip bracketed/parenthetical noise tags via regex (see conversation
  history / `asr::filter` module) matching keywords: `blank`, `silen`,
  `inaudible`, `click`, `music`, `noise`, `breath`, `cough`, `laugh`,
  `applause`, `typing`, `static` — case-insensitive, inside `[]`, `()`, or
  `**`.
- After stripping, require the remaining text to have at least 2
  alphabetic characters; otherwise treat as no-speech (`None`), do not
  forward to wake-match or LLM.
- Keep and forward text that mixes real speech with a trailing/leading
  noise tag — strip only the tag, keep the speech.
- Log raw (pre-filter) transcripts during initial deployment to refine the
  keyword list for this specific whisper build/model size.

## 8. Configuration & persistence

All runtime-editable config (system prompt, voice choice, idle timeout,
wake threshold, RAG similarity thresholds) lives in the `app_config` table
(`database_schema.md`) and is loaded at startup, editable via `/config` UI
+ API without process restart. Model file paths, ports, and DB path remain
in `config.toml` on disk (require restart to change — these are
deployment-time, not runtime-tuning, concerns).

## 9. Observability

- Structured logging via `tracing`, one log line per state transition in
  the orchestrator (with timing) — this is what you'll use to tune wake
  threshold, timeout duration, and RAG similarity threshold empirically.
- Log raw vs. filtered ASR transcripts at `debug` level during initial
  tuning; drop to `info`-only (filtered result + timing) once thresholds
  are settled.
