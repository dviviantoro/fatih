# Fatih

A fully offline, Rust-native voice assistant robot for the **Jetson Orin Nano
Super**: wake-word detection → speech-to-text → RAG-augmented LLM reasoning →
streamed text-to-speech, plus a local web UI for chat, hands-free voice,
document upload, and configuration.

No cloud APIs are used at runtime — LLM, ASR, TTS, wake-word, and embeddings
all run on-device. See [`CLAUDE.md`](CLAUDE.md), [`docs/PRD.md`](docs/PRD.md),
[`docs/architecture.md`](docs/architecture.md), [`docs/ui_architecture.md`](docs/ui_architecture.md),
[`docs/database_schema.md`](docs/database_schema.md), and
[`docs/api_endpoint.md`](docs/api_endpoint.md) for the full design docs this
project was built against.

## Features

- **Hands-free voice loop**: say "fatih", get an acknowledgement, ask a
  question, hear a streamed spoken answer — with barge-in (interrupt the
  robot mid-sentence) and an idle-timeout earcon if you trail off.
- **Browser voice/chat UI**: the same backend also serves a `/voice` page —
  click Start once and it runs the exact same wake-word/VAD/barge-in state
  machine as the physical robot, just over your browser's mic/speaker
  instead of `cpal` — plus a `/chat` page (streamed text chat).
- **RAG knowledge base**: upload PDF/TXT/MD documents; the assistant answers
  from them when relevant and ignores them otherwise, with sources shown per
  answer.
- **Multilingual**: ASR, wake-word, and embeddings all handle English,
  Indonesian, and Arabic (Supertonic TTS covers 31 languages total).
- **Fully local config**: system prompt, voice, idle timeout, wake
  sensitivity, and RAG thresholds are all editable from `/config`, no
  restart required.

## Architecture at a glance

| Crate | Responsibility |
|---|---|
| `wakeword` | openWakeWord-style ONNX pipeline (melspectrogram → embedding → classifier) |
| `vad` | webrtc-vad wrapper + utterance/barge-in segmentation |
| `asr` | Speech-to-text via a `whisper-server` subprocess (whisper.cpp) |
| `llm` | LLM inference via `llama-cpp-2` (in-process, CUDA), streaming generation |
| `tts` | Supertonic ONNX text-to-speech + sentence-boundary chunker |
| `rag` | Document ingestion, embedding, router, brute-force retrieval |
| `audio` | `cpal` mic capture / speaker playback, barge-in support |
| `orchestrator` | The hands-free state machine tying wake→listen→transcribe→route→generate→speak together |
| `db` | SQLite access layer (`rusqlite`) |
| `api` | `axum` HTTP + WebSocket server, Swagger UI, static web UI — the `fatih-server` binary |

One binary, `fatih-server`, runs everything: the web API/UI *and* the
hands-free orchestrator loop (against physical audio hardware when
available) at the same time.

**Why `llama-cpp-2` needs no separate llama.cpp build**: the crate vendors
and compiles its own copy of llama.cpp from source (with CUDA) as part of
`cargo build`. **`whisper.cpp` is different** — ASR runs by spawning
`whisper.cpp`'s own `whisper-server` binary as a subprocess and talking to
it over local HTTP, so you do need to build `whisper.cpp` yourself (see
below). This split happened because `llama-cpp-sys-2` and `whisper-rs-sys`
each statically link their own private copy of `ggml`, which collide at
link time if both are linked in-process into one binary — see
`crates/asr/src/lib.rs` for the full story.

## Pipelines

The high-level crate table above says *what* each piece is; this section
walks through *how data actually flows* end to end.

### 1. Audio preprocessing (mic → wake word → VAD)

```
cpal mic capture (native rate, any channel count)
  → downmix to mono, resample to 16kHz            (audio::MicStream)
  → fixed-size frames, two consumers:
      ├─ wakeword: raw PCM16-magnitude f32, buffered internally into
      │  1280-sample (80ms) chunks                (wakeword::WakewordEngine)
      │    melspectrogram.onnx  (80ms chunk + 30ms context → mel frames)
      │      → embedding_model.onnx (76-frame sliding window, stride 8
      │        → one 96-dim embedding per 80ms)
      │        → classifier head (16-embedding window → wake score 0..1)
      │  scored every 80ms; ≥2 consecutive frames above `wake_threshold`
      │  (WakeDebouncer) fires a wake event
      └─ vad: 20ms i16 frames                      (vad::UtteranceSegmenter)
         webrtc-vad speech/silence per frame → accumulates a speech buffer,
         ends the utterance after `trailing_silence_ms` of silence
         following at least `min_speech_ms` of speech (defaults: 600ms /
         200ms) — a too-short blip is discarded rather than treated as an
         utterance
```

The **input side** of resampling (`MicStream`) is a custom continuous
linear-interpolation resampler (`audio::StreamResampler`) that carries
fractional phase across callback boundaries, since cpal delivers small,
irregularly-sized buffers continuously rather than one clip at a time. The
**output side** (`PlaybackQueue`) resamples each synthesized chunk in one
shot instead, since TTS produces whole chunks, not a continuous stream.

### 2. Hands-free interaction pipeline (the orchestrator state machine)

```
IDLE_LISTENING → (wake word ≥ threshold, 2 consecutive frames)
ACK            → play a short "Fatih!" ack, synthesized fresh each time so
                 it reflects whatever voice/language is currently configured
LISTENING      → VAD-gated recording; idle-timeout timer runs until speech
                 starts, then only trailing-silence ends the turn
TRANSCRIBING   → whisper-server subprocess; noise-tag filter applied (see
                 §5 below) — empty result after filtering → back to IDLE
ROUTING        → embed the query, check it against the RAG index (§4)
GENERATING     → LLM streams tokens; sentence chunker (§3) hands complete
                 sentences to TTS as soon as they're ready
SPEAKING       → chunks play in order as they're synthesized, overlapping
                 with ongoing generation; VAD on the live mic feed watches
                 for barge-in (3 consecutive speech frames while speaking)
                 → flush playback, drop the generation stream, jump straight
                 back to LISTENING (skipping ACK)
             → (generation done, playback drained) → IDLE_LISTENING
```

This is one long-lived async task (`orchestrator::run_with`) driven by
`tokio::select!` over mic frames and timers — see
`crates/orchestrator/src/lib.rs`. The state machine itself is generic over a
`FrameSource` (where mic frames come from) and `PlaybackSink` (where
synthesized audio goes), so the *exact same* wake-word/VAD/barge-in logic
drives both the physical mic/speaker (via `cpal`, `orchestrator::run`) and
the browser `/voice` page's WebSocket session (`crates/api/src/ws.rs`) — the
browser just streams raw PCM continuously between a `start_session` and
`stop_session` message; there's no separate push-to-talk protocol to keep in
sync with the physical loop's behavior.

### 3. Streaming LLM → TTS pipeline (why responses start speaking before they finish generating)

Raw LLM token pieces are fed through `tts::SentenceChunker` one piece at a
time, which only emits a chunk once it's confident it has a complete
sentence:

- Primary split on sentence-enders (`. ! ? \n`).
- Guards against false splits: won't split on `.` if preceded by a digit
  (decimals like "3.14"), preceded by a known abbreviation ("Dr.", "etc."),
  or immediately followed by a lowercase letter.
- Falls back to splitting on a comma if the buffer exceeds 30 words without
  a sentence-ender (caps worst-case time-to-first-audio on run-on output).
- Merges fragments shorter than 3 words into the next chunk instead of
  synthesizing a tiny, prosody-poor clip.
- Flushes whatever remains, unconditionally, once the LLM stream ends.

Each emitted chunk is synthesized (Supertonic, 8 diffusion steps) and
handed to the playback queue immediately — generation, synthesis, and
playback all overlap in time. Ordering is guaranteed for free: each stage
has exactly one consumer, so chunk *N*'s audio can't play before chunk
*N-1*'s even if synthesis for *N* finishes first.

Before any of this, `tts::text::preprocess_text` normalizes the input text
per chunk: NFKD unicode normalization, emoji stripping, whitespace-before-
punctuation cleanup, and wrapping in a `<lang>...</lang>` tag so Supertonic
picks the right phonemization for the configured language.

### 4. RAG pipeline

**Ingestion** (`rag::ingest_document`, runs as a background task per
upload, document status moves `pending → processing → ready`/`failed`):

```
extract_text (PDF via pdf-extract / TXT / MD)
  → chunk_text: fixed 500-word windows, 50-word overlap
  → per chunk, one LLM call → strict-JSON prompt →
      { entities: [{text, label}], topics: [..2-3 tags..], summary }
    (a malformed/unparseable response degrades to empty metadata for that
    chunk rather than failing the whole document — the chunk's raw text
    and embedding are still useful for retrieval either way)
  → embed each chunk (see below) → persist chunk row
  → after all chunks: one more LLM call over the concatenation of chunk
    summaries (not the raw text) → document-level summary + topics
  → embed the document summary → persist, mark `ready`
  → in-memory RetrievalIndex rebuilt from SQLite
```

**Embedding** (`rag::EmbeddingEngine`, `Xenova/paraphrase-multilingual-MiniLM-L12-v2`,
384-dim, 50+ languages): tokenize → run the ONNX encoder → the graph only
outputs raw per-token `last_hidden_state`, so attention-mask-weighted mean
pooling and L2 normalization happen in Rust afterward (the standard
sentence-transformers postprocessing, not baked into the graph).

**Retrieval / router** (`rag::build_context`, runs on every chat/voice
turn): brute-force cosine similarity, entirely in memory (architecture.md
§6.3 — this is a personal knowledge base, not a search engine; no vector DB
needed at this scale).

```
embed the query
  → compare against document-level summary embeddings first (cheap)
    — nothing clears `rag_document_similarity_threshold` (default 0.45)?
      → skip RAG entirely, answer from system prompt + history alone
  → chunk-level cosine search, restricted to matched documents,
    top `rag_chunk_top_k` (default 4)
  → matched chunks formatted into a context block, injected as an extra
    system-role message just before the user's question
  → sources (chunk id, document id, similarity score) persisted to
    `message_sources` and shown in the UI under the answer
```

Note the two-stage design: matching against a handful of *document-level*
summaries first is what keeps this cheap as the corpus grows, since the
expensive chunk-level search only ever runs over the documents that already
passed the first, cheap filter.

### 5. ASR noise-tag filtering

Applied to every whisper-server transcript before it reaches the LLM or
wake-fuzzy-matching: strips bracketed/parenthetical noise tags — `[BLANK_AUDIO]`,
`(clicking)`, `**laughing**`, etc. — matching keywords `blank`, `silen`,
`inaudible`, `click`, `music`, `noise`, `breath`, `cough`, `laugh`,
`applause`, `typing`, `static` (case-insensitive). If fewer than 2
alphabetic characters remain after stripping, the result is treated as "no
usable speech" (`None`) rather than forwarded downstream. Real speech mixed
with a trailing/leading noise tag keeps the speech, drops only the tag. The
raw (pre-filter) transcript is still persisted separately (`raw_asr_text`)
for debugging.

## Hardware requirements

- **Target**: Jetson Orin Nano Super (67 TOPS mode), aarch64, CUDA compute
  capability 8.7. `.cargo/config.toml` pins `CMAKE_CUDA_ARCHITECTURES=87` for
  this — change it if building for different hardware.
- Also builds and runs on any aarch64/x86_64 Linux box with a CUDA GPU (or
  CPU-only, more slowly) for development — everything in this repo was
  built and tested on a Jetson without a mic/speaker attached yet, using the
  browser-based `/voice` and `/chat` pages as a stand-in.
- Mic + speaker (physical, for the hands-free loop) or just a browser (for
  `/voice` / `/chat`) — the assistant works either way.
- **RAM**: linking the full binary (CUDA + ONNX Runtime + everything
  statically linked in) can OOM a linker on constrained devices. If
  `cargo build`/`cargo test` gets killed by the linker with signal 9, retry
  with reduced parallelism: `cargo build -j 2`.

## Prerequisites

```bash
# Rust (stable)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# System packages (Ubuntu/JetPack)
sudo apt-get update
sudo apt-get install -y build-essential cmake libclang-20-dev libasound2-dev \
    pkg-config python3-venv

# CUDA toolkit — already present on JetPack; otherwise install separately
# and ensure `nvcc` is on PATH.
```

## Setup

### 1. Clone this repo and whisper.cpp as siblings

`config.toml` expects `whisper.cpp` to be built one directory up from this
repo (`../whisper.cpp` relative to the repo root):

```bash
cd ~/Project   # or wherever you keep both
git clone <this-repo-url> fatih
git clone https://github.com/ggerganov/whisper.cpp
cd whisper.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j"$(nproc)"
```

(Adjust `CMAKE_CUDA_ARCHITECTURES` for your GPU if not a Jetson Orin.)

### 2. Download the models

`models/` is gitignored (large binary files) — fetch them once:

```bash
cd fatih
mkdir -p models/{llm,asr,tts,embedding,wakeword}

# LLM — Qwen2.5-3B-Instruct, Q4_K_M quantization (~2.1GB)
curl -L -o models/llm/model.gguf \
  "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"

# Whisper ASR — multilingual base + small GGML models, via whisper.cpp's own script
bash ../whisper.cpp/models/download-ggml-model.sh base   ../whisper.cpp/models
bash ../whisper.cpp/models/download-ggml-model.sh small  ../whisper.cpp/models
cp ../whisper.cpp/models/ggml-base.bin  models/asr/base.bin
cp ../whisper.cpp/models/ggml-small.bin models/asr/small.bin

# Supertonic TTS — ONNX pipeline + voice styles (~380MB)
huggingface-cli download Supertone/supertonic --local-dir models/tts --exclude "*.yml" "README.md" "LICENSE" ".gitattributes"
# (or: git clone https://huggingface.co/Supertone/supertonic models/tts)

# Multilingual sentence embeddings, for RAG (~470MB)
curl -L -o models/embedding/model.onnx     "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/onnx/model.onnx"
curl -L -o models/embedding/tokenizer.json "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/tokenizer.json"
curl -L -o models/embedding/config.json    "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/config.json"

# openWakeWord shared feature-extractor assets (melspectrogram + embedding, ~2.4MB)
curl -L -o models/wakeword/melspectrogram.onnx  "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx"
curl -L -o models/wakeword/embedding_model.onnx "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx"
```

**The custom "fatih" wake-word classifier** (`models/wakeword/fatih_v1.onnx`)
is this project's own trained artifact — see
[Custom wake-word model](#custom-wake-word-model-fatih_v1onnx) below. It is
currently also gitignored (everything under `models/` is); if you're working
from a fresh clone rather than this exact machine, you'll need to retrain it
(instructions below) or copy it over from a machine that has it. **Consider
un-gitignoring this one ~1MB file** if you want it version-controlled.

### 3. Configure

```bash
cp config.example.toml config.toml   # done automatically on first run too
```

Edit `config.toml` if your model paths, ports, or the `whisper.cpp` location
differ from the defaults above.

### 4. Build and run

```bash
cargo build --release
cargo run --release --bin fatih-server
```

First build compiles `llama-cpp-sys-2` (CUDA) and `whisper-rs-sys`-adjacent
crates from scratch — expect this to take a while (15-20+ minutes) the very
first time; subsequent builds are incremental. First **run** also takes a
minute or so to load the LLM/ASR/TTS/embedding models into memory.

Once you see `fatih-server listening on 0.0.0.0:8080` in the logs, open:

- **`http://<host>:8080/`** — dashboard (orchestrator state, recent
  conversation, quick links)
- **`http://<host>:8080/chat`** — text chat
- **`http://<host>:8080/voice`** — hands-free voice via your browser's
  mic/speaker: click Start once, then say "fatih" like you would to the
  physical robot. **Requires a secure context** — HTTPS, or HTTP on
  `localhost` specifically; browsers block mic access on plain `http://` to
  a LAN IP, which is the most common reason "nothing happens" on this page.
  Test directly on the Jetson (`http://localhost:8080/voice`) or set up
  HTTPS for LAN access.
- **`http://<host>:8080/knowledge`** — upload and manage documents
- **`http://<host>:8080/config`** — system prompt, voice, thresholds
- **`http://<host>:8080/swagger-ui`** — interactive REST API docs

If a mic/speaker is physically attached to the Jetson, the same backend
also runs the fully hands-free loop (say "fatih" from across the room) —
no separate process needed. If no audio hardware is present,
`orchestrator::run` fails fast at startup and logs a warning; everything
else keeps working normally.

## Custom wake-word model (`fatih_v1.onnx`)

The "fatih" wake word was trained entirely from **synthetic data generated
by this project's own Supertonic TTS** — no microphone recordings needed.
Rough outline (see `crates/wakeword/` and the training script referenced in
its tests for full detail):

1. Batch-synthesize hundreds of "fatih" utterances across all 10 voices, 3
   languages (en/id/ar), and varying speeds — via
   `cargo run --release -p tts --bin tts-gen-wakeword-clips`.
2. Synthesize adversarial/generic negative phrases the same way, plus real
   speech chunks (e.g. a public-domain speech recording) as hard negatives.
3. Compute openWakeWord-style melspectrogram → embedding features for every
   clip (Python, one-time, via `openwakeword`'s own feature extractor for
   numerical parity with the Rust runtime pipeline).
4. Train a small classifier head (PyTorch, CPU, a few hundred training
   steps) and export to ONNX.

On held-out voices/languages never seen during training, `fatih_v1.onnx`
scores >0.998 on positive detections and <0.01 on unrelated speech —
verified against the actual Rust inference pipeline in
`crates/wakeword/tests/pipeline_validation.rs` (run with
`cargo test -p wakeword -- --include-ignored`, since it needs the real
model files). **Known limitation**: it has at least one false-positive gap
on close phonetic neighbors — "fatty" scores ~0.985. This is an expected
limitation of a synthetic-only v1 dataset; retraining with real microphone
recordings once hardware is attached (mixing them into the same pipeline)
would be the natural next step.

## Testing

```bash
cargo test --workspace          # unit tests (fast, no model files needed)
cargo test --workspace -j 2     # if the linker gets OOM-killed at default parallelism
cargo test --workspace -- --include-ignored   # also runs model-dependent integration tests
```

Model-dependent tests (ONNX wake-word validation, etc.) are `#[ignore]`d by
default per `CLAUDE.md`'s testing conventions, since the model files aren't
present in CI.

## Known limitations / open items

- **No physical mic/speaker testing yet** — the wake-word/VAD/barge-in state
  machine itself is fully validated end-to-end (including real wake-word
  detection mid-stream) via a simulated continuous-audio WebSocket client
  against `/ws/voice`, and interactively via the browser `/voice` page. What
  hasn't been tested is the `cpal` physical-device path specifically —
  pending a mic/speaker actually being attached to the Jetson.
- **`fatih_v1.onnx` false-positive gap** on "fatty" (see above).
- **UI uses plain static HTML + vanilla JS**, not htmx/askama as
  `ui_architecture.md` suggests — this matches the pattern already shipped
  for `/voice` and avoids vendoring htmx for fully-offline use; revisit if
  the page count grows enough to justify it.
- **RAG similarity thresholds are approximate defaults** — a real ingested
  document's `rag_document_similarity_threshold` was empirically tuned from
  0.55 down to 0.45 during testing (see `docs/database_schema.md`), but the
  right value depends on your documents and query style; use `/config` to
  tune it for your own use.
- **Always stop the server with Ctrl+C/SIGTERM, not `kill -9`** — graceful
  shutdown is what actually kills the `whisper-server` subprocess
  (`kill_on_drop` only fires on a real Rust `Drop`, which `SIGKILL` never
  triggers). A hard-killed `fatih-server` leaves an ~800MB orphaned
  `whisper-server` process behind; check `ps aux | grep whisper-server` if
  memory seems to be leaking across restarts during development.

## Project layout

```
fatih/
├── Cargo.toml               # workspace root
├── .cargo/config.toml       # CMAKE_CUDA_ARCHITECTURES pin for Jetson Orin
├── config.toml              # local config (gitignored; copied from config.example.toml)
├── config.example.toml
├── crates/                  # see architecture table above
├── web/static/              # server-rendered HTML + vanilla JS pages
├── models/                  # gguf / onnx model files (gitignored, see Setup)
├── data/                    # sqlite db (gitignored)
└── docs/                    # design docs this project was built against
```
