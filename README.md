# Robot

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
| `api` | `axum` HTTP + WebSocket server, Swagger UI, static web UI — the `robot-server` binary |

One binary, `robot-server`, runs everything: the web API/UI *and* the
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
ACK            → play the configured ack phrase (short, e.g. "Yes?"),
                 synthesized fresh each time so it reflects whatever
                 voice/language is currently configured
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
git clone <this-repo-url> robot
git clone https://github.com/ggerganov/whisper.cpp
cd whisper.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j"$(nproc)"
```

(Adjust `CMAKE_CUDA_ARCHITECTURES` for your GPU if not a Jetson Orin.)

### 2. Download the models

`models/` is gitignored (large binary files) — fetch them once:

```bash
cd robot
mkdir -p models/{llm,asr,tts,embedding,wakeword}

# LLM — Qwen2.5-3B-Instruct, Q4_K_M quantization (~2.1GB)
curl -L -o models/llm/model.gguf \
  "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"

# Whisper ASR — multilingual base + small GGML models, via whisper.cpp's own script
bash ../whisper.cpp/models/download-ggml-model.sh base   ../whisper.cpp/models
bash ../whisper.cpp/models/download-ggml-model.sh small  ../whisper.cpp/models
cp ../whisper.cpp/models/ggml-base.bin  models/asr/base.bin
cp ../whisper.cpp/models/ggml-small.bin models/asr/small.bin

# Optional, more accurate ASR — large-v3-turbo. Any .bin dropped in
# models/asr/ shows up in /config's "Speech-to-text model" dropdown, so you
# can A/B them by switching + restarting. See RESOURCE.md for measured
# RAM/latency of each on the Orin Nano.
curl -L -o models/asr/large-v3-turbo-q5_0.bin \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"   # 547MB
curl -L -o models/asr/large-v3-turbo.bin \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"        # 1.5GB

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

**The custom "fatih" wake-word classifier** (`models/wakeword/wakeword_v1.onnx`)
is this project's own trained artifact — see
[Custom wake-word model](#custom-wake-word-model-wakeword_v1onnx) below. It is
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
cargo run --release --bin robot-server
```

First build compiles `llama-cpp-sys-2` (CUDA) and `whisper-rs-sys`-adjacent
crates from scratch — expect this to take a while (15-20+ minutes) the very
first time; subsequent builds are incremental. First **run** also takes a
minute or so to load the LLM/ASR/TTS/embedding models into memory.

Once you see `robot-server listening on 0.0.0.0:8080` in the logs, open:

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
- **`http://<host>:8080/monitor`** — live CPU / GPU / memory / power /
  temperature for the board, plus per-process memory and CPU for
  `robot-server` and its `whisper-server` subprocess. A much smaller
  answer to the question `jtop` answers; see below.
- **`http://<host>:8080/config`** — system prompt, voice, thresholds,
  conversation memory, and the LLM / embedding / speech-to-text model
  pickers (model swaps need a `robot-server` restart — they are not
  hot-reloadable)
- **`http://<host>:8080/swagger-ui`** — interactive REST API docs

If a mic/speaker is physically attached to the Jetson, the same backend
also runs the fully hands-free loop (say "fatih" from across the room) —
no separate process needed. If no audio hardware is present,
`orchestrator::run` fails fast at startup and logs a warning; everything
else keeps working normally.

## Resource monitoring (`/monitor`)

On a board with 7.4GB of unified CPU+GPU memory, "what is using the memory
right now" is a question you ask constantly — `RESOURCE.md` covers the
measured steady state, and `/monitor` shows the live version:

- **CPU** — aggregate and per-core busy percentage, with per-core frequency
- **GPU** — busy percentage and current/max clock (the GPU idles at 306 MHz
  and boosts to 918 MHz under load, which is a good at-a-glance signal that
  inference is actually running on the GPU and not silently on the CPU)
- **Memory** — used/available and swap, using `MemAvailable` rather than
  `MemFree`, which is the number that actually predicts an OOM here
- **Power and temperature** — the board's three INA3221 rails (`VDD_IN` is
  total draw) and every populated thermal zone
- **Robot processes** — resident memory and CPU for `robot-server` and the
  `whisper-server` subprocess, the two largest consumers

Everything is read directly from `/proc` and `/sys` in Rust — there is no
`tegrastats` or `jtop` subprocess to supervise. One background task samples
once a second into a shared snapshot and `GET /api/system` serves the latest
one, so any number of open browser tabs costs the same as none. The page
polls at a selectable 1s/2s/5s (or pause) and stops polling entirely while
the tab is hidden.

## Backends: offline (default) or OpenRouter

Each of the three model stages picks its own backend independently in
`/config`, so you can run (say) a cloud LLM with local speech, or local
everything. **All three default to local, and nothing leaves the device
unless you change one.** They share a single OpenRouter API key.

| Stage | Offline (default) | Online |
|---|---|---|
| **LLM** | llama.cpp model from `config.toml` | OpenRouter `/chat/completions` |
| **Speech-to-text** | bundled `whisper-server` | OpenRouter `/audio/transcriptions` |
| **Text-to-speech** | Supertonic on-device | OpenRouter `/audio/speech` |

Shared behaviour across all three:

- **Switching is immediate** — no restart, unlike changing model *paths*. The
  local engines stay loaded, so switching back is instant.
- **Half-configured falls back to local**, with a warning. A missing key or
  model leaves a working robot rather than a mute/deaf one.
- **A failed cloud request falls back to local for that turn** rather than
  losing it: a failed transcription is retried on local whisper, and a failed
  synthesis speaks that sentence in the local voice.
- **The API key is never sent back to the browser** — `GET /api/config`
  exposes only `openrouter_api_key_set` and the last four characters.

> **This is the one feature that opts out of the project's offline
> guarantee**, by design, as an explicit per-deployment choice. Online LLM
> sends prompts, history and retrieved document text; online speech-to-text
> uploads **recorded audio of everything the robot hears**; online
> text-to-speech sends the text of every spoken reply.

### Picking models

- **LLM** — typeahead over the full catalogue (400+), with context window and
  price per model.
- **Speech-to-text** — filtered to models that accept audio input (~38), so
  the list is only things that can actually transcribe.
- **Text-to-speech** — a dropdown of known speech models plus any catalogue
  model that emits audio. The dedicated speech models that serve
  `/audio/speech` are *not* in OpenRouter's chat catalogue, and the handful
  that are mostly generate music, so this list is curated and marked
  *(suggested)*. **Use "▶ Test voice"** — it synthesizes a phrase and plays it
  in the browser — to confirm a model/voice works for your account before
  saving it.
- **"Test connection"** (LLM) sends one tiny completion and reports the
  provider's own error message, so a bad key, a rate limit, and no route to
  the internet are told apart.

Sample rate travels *with* synthesized audio rather than being read from the
engine, because Supertonic emits 44.1 kHz and cloud providers commonly 24 kHz
— mismatching the two is what makes speech play back chipmunked.

## LLM backend detail

By default every model runs on the device and nothing leaves it. `/config` →
**LLM backend** can instead point chat, voice, and document ingestion at a
cloud model through [OpenRouter](https://openrouter.ai):

| Setting | Meaning |
|---|---|
| **Offline — local model on this device** *(default)* | The llama.cpp model from `config.toml`. No network. |
| **Online — OpenRouter API** | Prompts are answered by a cloud model. Needs an API key and a model id. |

> **This is the one feature that opts out of the project's offline
> guarantee.** Selecting online sends your prompts, conversation history, and
> any text retrieved from your uploaded documents to OpenRouter and on to
> whichever provider serves the model you choose. It contradicts `CLAUDE.md`'s
> hard constraint #2 by design, as an explicit per-deployment choice — the
> default remains fully local.

Details worth knowing:

- **Switching is immediate** — no restart, unlike changing model *paths*. The
  local model stays loaded either way, so switching back is instant.
- **Half-configured falls back to local.** Selecting online without both a key
  and a model logs a warning and uses the local model, so a typo leaves a
  working robot rather than a mute one.
- **The API key is never sent back to the browser.** `GET /api/config` exposes
  only `openrouter_api_key_set` and the last four characters. Saving the form
  with the key field empty keeps the stored key; removing it is a separate
  explicit action.
- **The model list is fetched live** from OpenRouter (400+ models, with context
  window and price), and the field also accepts a typed id so a known model can
  be configured without the list loading.
- **"Test connection"** sends one tiny completion and reports the real outcome
  — the API's own message on failure, so a bad key, a rate limit, and no route
  to the internet are told apart.
- **Streaming works the same either way**, so sentence-boundary chunking and
  the TTS handoff are unchanged (`CLAUDE.md` §6).
- Only `/config` ever reaches the internet on the local backend; chat and voice
  turns make no outbound requests at all.

## Robot behaviour, motion, and compute placement

All of this lives on `/config`'s **Robot** tab (and the per-stage device
pickers on the Language model / Speech tabs).

### Interaction mode

| Mode | Behaviour |
|---|---|
| **Wake word** *(default)* | Say the wake word, get an ack, then ask. |
| **Natural** | No wake gate and no ack — anything you say becomes a question. |

Natural mode only suits a room the robot has to itself: *every* utterance it
picks up, including other people talking, becomes a turn.

### Interrupting a reply (barge-in)

Saying the **wake word** while the robot is talking cuts it off, flushes
queued audio, and drops straight back to listening — no second wake needed.
The partial reply is still saved to history, because it was spoken aloud.

It listens for the wake word specifically rather than any speech, and that is
a hardware constraint, not a preference: **this board has no acoustic echo
cancellation**, so with the mic live during playback a loudness/VAD trigger
fires on the robot's own voice. The trained detector doesn't, because the
robot never says its own wake word. The mic is only muted when barge-in is
off. Browser voice sessions get an `interrupt` event so they flush their own
buffered audio instead of talking over you.

### Compute device per offline stage

The LLM, speech-to-text, and text-to-speech engines each choose **GPU**
(default) or **CPU**. All three are restart-only — the device is fixed when
the model loads. Useful because the GPU shares one 7.4 GB pool with the CPU,
so moving a stage off it frees working set for the others; it's also how you
isolate whether a stage is genuinely CUDA-accelerated. GPU still falls back
to CPU on its own if CUDA is unavailable.

### Microcontroller (emotion, wheels, arms)

Optional link to a motion controller over USB/UART. Modes: **not attached**
(default), **serial**, or **simulated** (frames logged, no hardware — so the
whole path can be tested before the robot exists).

The protocol is **JSON Lines over serial**, one object per line, documented in
`crates/mcu/src/protocol.rs`:

```
{"cmd":"emotion","emotion":"happy"}
{"cmd":"drive","vx":0.5,"vy":0.0,"omega":0.0,"ms":800}
{"cmd":"upper_arm","side":"left","pitch":45,"roll":0,"ms":600}
{"cmd":"forearm","side":"right","bend":90,"twist":0,"ms":600}
{"cmd":"stop"}
{"cmd":"ping"}
```

Firmware answers `{"ok":true}`; the host logs replies but **never waits for
them**, so a wedged servo can't stop the robot from talking. Design rules the
firmware can rely on:

- **Every motion command is time-bounded** (`ms`, 50–5000) and the firmware is
  expected to stop when the window expires. That's a deadman switch: if the
  host dies mid-drive, the robot stops instead of driving into a wall.
- **Velocities are normalized −1..1**, not physical units — the firmware owns
  the mapping to its own geometry. Angles are degrees.
- **Values are clamped host-side** before transmission (NaN included), so
  firmware can trust its inputs.

"Let the assistant move the robot" is **off by default**: it hands physical
actuators to a language model. When on, the model may append one
`<robot>...</robot>` block after its reply; the block is stripped from the
*streamed* text before it reaches TTS, so the robot never reads JSON aloud,
and it's excluded from saved history too.

## Conversation memory (context window)

The assistant follows the thread of a conversation rather than answering
each utterance cold. Two `/config` settings control it, because "the robot
forgot what we were talking about" has two different causes:

| Setting | Default | What it controls |
|---|---|---|
| **Remember last N exchanges** (`conversation_memory_turns`) | 8 | How many recent user+assistant pairs are replayed into the prompt. **0 = one-shot**, no memory at all. |
| **Resume previous conversation within (minutes)** (`conversation_resume_minutes`) | 30 | Whether a *new voice session* continues the most recent voice conversation instead of starting blank. **0 = always start fresh.** |

The first bounds how much is remembered. History is replayed through the
same shared helper (`db::history_window`) on every path — typed chat,
browser `/voice`, phone `/ptt`, and the physical hands-free loop — so they
can't drift apart, and it is still trimmed further if it would overflow the
model's context window. Both take effect on the next turn; no restart.

The second is what makes memory survive a **dropped connection**. Each
WebSocket connect and each `robot-server` restart used to open a brand-new
conversation, so a phone locking its screen or backgrounding the `/ptt` tab
came back with no idea what had just been discussed — even though history
*within* a session had always worked. Now a new voice session rejoins the
last voice conversation if it was active recently. Conversations that never
received a message are skipped, and typed-chat conversations are never
resumed by a voice session.

Set `conversation_resume_minutes` to 0 if you would rather every wake start
a clean slate.

## Custom wake-word model (`wakeword_v1.onnx`, and training/switching phrases)

The "fatih" wake word was trained entirely from **synthetic data generated
by this project's own Supertonic TTS** — no microphone recordings needed —
using the same pipeline described below. This deployment currently runs a
"Roger" model trained the same way; `wakeword_v1.onnx` ("fatih") is kept
on disk rather than deleted, so switching back never needs retraining.

`/config`'s "Wake word" section has two parts:

- **Active wake word** — a dropdown of every model ever trained on this
  device (backed by `GET /api/wakeword/models`, which scans
  `models/wakeword/*.onnx`), plus an "Activate" button. Activating
  re-points `config.toml`'s `wakeword_classifier_filename` at the chosen
  file and syncs `AppConfig.wake_phrase` (the fuzzy ASR-backup target) to
  match — but per CLAUDE.md, model paths aren't hot-reloadable, so it only
  takes effect on the next `robot-server` restart.
- **Train a new wake word** — a text field + button for a phrase not yet
  in the dropdown. Runs `scripts/train_wakeword.py` as a background job
  with a live progress bar (`POST`/`GET /api/wakeword/retrain`); once done,
  the new model is added to the dropdown above (not activated
  automatically — activating is a separate, deliberate step).

To train from the command line instead of `/config`, either build the
Python environment once and run the script directly, or reuse
`scripts/.venv` if `/config` has already created it:

```bash
python3 -m venv scripts/.venv   # one-time
scripts/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
scripts/.venv/bin/pip install numpy scipy onnx openwakeword
scripts/.venv/bin/python scripts/train_wakeword.py "YourPhrase" \
    --output models/wakeword/wakeword_yourphrase.onnx
```

`scripts/train_wakeword.py` (Python, one-time/offline — CLAUDE.md's
explicit exception to the Rust-only rule):

1. Batch-synthesizes clips of the target phrase across all 10 voices, 3
   languages (en/id/ar), and varying speeds — via the already-built
   `tts-gen-wakeword-clips` Rust binary (`cargo build --release -p tts
   --bin tts-gen-wakeword-clips`).
2. Synthesizes adversarial/generic negative phrases the same way, plus real
   speech (`crates/wakeword/tests/fixtures/jfk_negative.wav`) and the
   repo's other wake-phrase fixtures as hard negatives.
3. Computes openWakeWord-style melspectrogram → embedding features for
   every clip via the pip `openwakeword` package's own feature extractor,
   pointed at *this repo's* `models/wakeword/*.onnx` shared assets (not
   openwakeword's bundled copies) for numerical parity with the Rust
   runtime pipeline.
4. Trains a small classifier head (PyTorch, CPU, ~400 training steps) and
   exports it to ONNX, then sanity-checks it against held-out synthesized
   clips and the real JFK speech fixture before reporting success.

On held-out voices/languages never seen during training, `wakeword_v1.onnx`
(the original "fatih" model) scores >0.998 on positive detections and
<0.01 on unrelated speech — verified against the actual Rust inference
pipeline in `crates/wakeword/tests/pipeline_validation.rs` (run with
`cargo test -p wakeword -- --include-ignored`, since it needs the real
model files). **Known limitation**: it has at least one false-positive gap
on close phonetic neighbors — "fatty" scores ~0.985. This is an expected
limitation of a synthetic-only dataset; retraining with real microphone
recordings mixed into the same pipeline would improve on it further.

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
- **`wakeword_v1.onnx` false-positive gap** on "fatty" (see above).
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
  triggers). A hard-killed `robot-server` leaves an ~800MB orphaned
  `whisper-server` process behind; check `ps aux | grep whisper-server` if
  memory seems to be leaking across restarts during development.

## Project layout

```
robot/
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
