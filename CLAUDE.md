# CLAUDE.md — Project Guide for Claude Code

This file orients any coding agent (Claude Code) working in this repository.
Read this first, then `PRD.md`, `architecture.md`, `ui_architecture.md`,
`database_schema.md`, and `api_endpoint.md` before writing code.

## Project in one line

A fully offline, Rust-native voice assistant robot platform running on a
Jetson Orin Nano Super (67 TOPS): wake-word detection → speech-to-text →
RAG-augmented LLM reasoning → streamed text-to-speech, plus a local web UI
for chat, hands-free voice, document ingestion, and configuration. General
robot platform, not tied to a single persona/branding — the assistant's
name, system prompt, and default language are all configured via `/config`,
not hardcoded.

## Hard constraints — do not violate

1. **Rust-first.** All runtime services (wake word, VAD, ASR, LLM, TTS, RAG,
   web server) are Rust binaries/crates. Python is allowed only as an
   offline, one-time tool (e.g. training a custom openWakeWord model) —
   never as a runtime dependency.
2. **Offline by default at runtime.** ASR, TTS, embeddings, and the wake word
   are local-only, with no cloud path at all — do not add one. Everything
   must be able to run with no network.
   *One deliberate exception, added later:* the **LLM** may optionally be
   served by OpenRouter, selected per deployment via `/config`'s "LLM
   backend" setting (`app_config.llm_backend`, default `local`). It is
   opt-in, falls back to the local model when not fully configured, and is
   the only outbound call in the project — see `crates/llm/src/openrouter.rs`
   and README's "LLM backend" section. Treat "fully offline" as still true
   for every other stage, and as the default posture for the LLM too.
3. **Existing binaries to reuse, not replace:**
   - `llama.cpp` already built at `/home/nvidia/Project/llama.cpp`
   - `whisper.cpp` already built at `/home/nvidia/Project/whisper.cpp`
   Bind to these via `llama-cpp-2` / `whisper-rs`, or via their server
   binaries over a local socket if bindings prove unstable on this JetPack
   version — try bindings first.
4. **TTS engine is Supertonic** (ONNX-based, ~66–99M params). Run it via the
   `ort` crate (ONNX Runtime), not a Python subprocess.
5. **Wake word is openWakeWord**, currently custom-trained on the phrase
   **"Roger"** (`models/wakeword/wakeword_roger.onnx`, active via
   `config.toml`'s `wakeword_classifier_filename`) — this is this
   deployment's chosen wake phrase, not the platform's name; a different
   deployment can train a different phrase. The original "fatih" head
   (`wakeword_v1.onnx`) is kept on disk, not deleted, so switching back
   never needs retraining. Every phrase is baked into its own ONNX model's
   weights, so *creating* a new one means training — offline/Python,
   one-time, but *not* a config change and *not* new voice recordings:
   `scripts/train_wakeword.py` synthesizes its own training audio with this
   project's own TTS, so it's fully self-service — either run it directly
   (`scripts/.venv/bin/python scripts/train_wakeword.py "NewPhrase"`) or
   use `/config`'s "Wake word" section, which has two parts: "Active wake
   word" (a dropdown of every model ever trained here, `GET
   /api/wakeword/models`, with an "Activate" button that stages
   `config.toml` + restarts required) and "Train a new wake word" (runs
   the script as a background job with a live progress bar, adding the
   result to the dropdown — not activating it automatically). Any produced
   `.onnx` needs an explicit Activate + a `robot-server` restart to take
   effect — model paths aren't hot-reloadable.
   Separately, `AppConfig.wake_phrase` (`/config`'s "Fuzzy backup phrase"
   field, auto-synced on Activate) independently drives the *slower* fuzzy
   ASR-backup matcher in
   `orchestrator::wake_phrase` — it defaults to matching whatever the
   loaded model was trained on, but changing it alone (without retraining)
   only adds a spoken alias via that slower path; the fast ONNX head still
   requires the actual retrain to recognize a new phrase. Runtime inference
   is Rust + `ort`.
6. **Streaming is mandatory, not optional.** LLM tokens must be chunked on
   sentence boundaries and handed to TTS incrementally — never wait for full
   generation before starting synthesis. See `architecture.md` §Pipelining.
7. **SQLite** is the only datastore (via `rusqlite` or `sqlx`). No external
   DB server — this must run standalone on the device.

## Tech stack summary

| Layer | Choice |
|---|---|
| Language | Rust (stable), async via `tokio` |
| Wake word | openWakeWord ONNX graph, custom "fatih" head, via `ort` |
| VAD | `webrtc-vad` |
| ASR | whisper.cpp via `whisper-rs` |
| LLM | llama.cpp via `llama-cpp-2` |
| TTS | Supertonic ONNX via `ort` |
| Embeddings | small ONNX embedding model via `ort` |
| Web framework | `axum` + `tokio` |
| Frontend | server-rendered HTML + `htmx` (no separate JS build) |
| DB | SQLite via `rusqlite` |
| Audio I/O | `cpal` |
| API docs | `utoipa` + `utoipa-swagger-ui` |

## Repo layout (target)

```
robot/
├── Cargo.toml                # workspace root
├── crates/
│   ├── wakeword/              # openWakeWord ONNX inference
│   ├── vad/                   # webrtc-vad wrapper + segmentation
│   ├── asr/                   # whisper-rs wrapper + noise-tag filter
│   ├── llm/                   # llama-cpp-2 wrapper + token streaming
│   ├── tts/                   # supertonic ONNX wrapper + sentence chunker
│   ├── rag/                   # ingestion pipeline, router, vector search
│   ├── audio/                 # cpal mic/speaker I/O, barge-in handling
│   ├── orchestrator/          # state machine tying all crates together
│   ├── db/                    # SQLite schema, migrations, queries
│   └── api/                   # axum server: REST + WebSocket + Swagger UI
├── web/                       # htmx templates, static assets
├── models/                    # gguf / onnx model files (gitignored)
├── data/                      # sqlite db, uploaded docs (gitignored)
├── scripts/                   # one-time Python: wake word training;
│                               # one-time bash: CUDA ONNX Runtime build
└── docs/                      # this file and its siblings
```

## Coding conventions

- Prefer `Result<T, AppError>` with a single crate-wide error enum per
  crate; convert to `anyhow::Error` only at binary entry points.
- All cross-stage communication uses `tokio::sync::mpsc` channels — see
  `architecture.md` for the exact channel topology. Do not introduce shared
  mutable state where a channel would do.
- No `unwrap()`/`expect()` outside of `tests` and `main()` — this runs
  unattended on a robot, panics must not kill the whole process.
- Every public function that can fail on bad user input (uploaded doc,
  malformed config) returns a typed error the API layer can turn into a
  proper HTTP status — never `panic!`.
- Config is loaded once at startup from SQLite `app_config` table (see
  `database_schema.md`), and hot-reloadable via the `/config` UI without a
  process restart where feasible (system prompt, voice choice, idle
  timeout — not model paths).

## Build & run

```
cargo build --release
cargo run --release --bin robot-server
```

Model paths, DB path, and ports are read from `config.toml` at repo root
(created from `config.example.toml` on first run).

### GPU acceleration for TTS / RAG embeddings / wake word

The `ort` crate (used by `tts`, `rag`, `wakeword`) auto-downloads a prebuilt
ONNX Runtime, but that download service has **no CUDA build for
aarch64-unknown-linux-gnu at all** — only a CPU-only one, for any `ort`
version. Left alone, TTS/embedding/wake-word inference silently runs on
CPU while the GPU sits idle (visible in `jtop`/`tegrastats` as flat 0%
`GR3D_FREQ` during those stages) — llama.cpp (LLM) and whisper.cpp (ASR)
are unaffected; they're genuinely CUDA-accelerated already via their own
build flags.

Fixed by building ONNX Runtime with CUDA from source and pointing `ort` at
it instead of letting it download:

```
./scripts/build_onnxruntime_gpu.sh    # one-time, ~1-3h on Orin Nano
```

This clones ONNX Runtime `v1.28.0` (the exact version `ort`'s Rust bindings
in this workspace target), applies
`scripts/onnxruntime-jetson-cuda13.patch` (works around two genuine
upstream CMake/source bugs in the `--disable_contrib_ops` + CUDA
combination — see the patch file and the script's header comment for the
full story), builds it, and installs the resulting `.so`s to
`/usr/local/lib`. `../.cargo/config.toml`'s `ORT_LIB_LOCATION` /
`ORT_PREFER_DYNAMIC_LINK` env vars point `cargo build` at that install —
after running the script once, a normal `cargo build --release --workspace`
picks it up with no further steps. Contrib ops (Microsoft-specific ONNX
operator extensions) are deliberately left out of this build; our models
only need standard ONNX ops.

Each `ort::Session::builder()` call in `tts`/`rag`/`wakeword` requests the
CUDA execution provider and falls back to CPU (with a `tracing::warn!`, not
a panic) if it's ever unavailable — so this is a pure performance
optimization, not a hard runtime requirement; the project still runs
(just slower) without it.

### Memory footprint and safety

This board has **7.4GB of unified RAM**, shared between CPU and GPU and
across every model `robot-server` loads. It has been observed hitting the
kernel OOM killer for real — `robot-server` killed mid-run with zero
application-level log line, only visible via `dmesg`/`journalctl -k`.
Approximate resident footprint per component, at steady state:

| Component | Footprint | Loaded |
|---|---|---|
| LLM (`llama-cpp-2`, `n_gpu_layers=999`, `n_ctx=2048`) | ~2.5GB | eagerly, at startup, **after TTS** |
| ASR (`whisper-server` subprocess, `small.bin`) | ~1GB | eagerly, at startup |
| TTS (Supertonic, 4 ONNX sessions) | ~0.5GB | eagerly, **first of all** — see below |
| Wake word (3 small ONNX sessions, **CPU**) | negligible (~1% of one core) | eagerly, when the hands-free loop starts |
| RAG embeddings (`rag::SharedEmbeddingEngine`) | ~0.5-0.7GB | **lazily**, on first knowledge-base query or document upload |

The RAG embedding model is deliberately *not* loaded at startup — see
`SharedEmbeddingEngine`'s doc comment in `crates/rag/src/lib.rs`. Plain
conversation with no documents ingested never pays for it; the first
query that actually needs retrieval pays a one-time load cost, then it
stays resident for the rest of the process's life.

`robot-server`'s `main()` also fails fast at startup (same pattern as the
port-already-in-use check right above it in the code) if available
RAM+swap is already below ~3GB — see `check_available_memory` — rather
than proceeding into model loading and risking a silent OOM-kill partway
through. That function *additionally* warns (without exiting) when real
RAM alone is under ~3.2GB, because swap cannot back the GPU-resident
models. Both are floors, not guarantees: memory pressure can still rise
after startup succeeds.

Two things that make the difference between "runs fine" and "OOM-killed"
on this specific board:

1. **Never run `cargo build`/`cargo check` at the same time as a running
   `robot-server`.** This is the single most common cause of an actual OOM
   kill here — `rustc`/`nvcc` compiling `llama-cpp-sys-2`'s CUDA kernels is
   memory-hungry on its own, and doing that concurrently with an already-
   loaded ~4GB `robot-server` process reliably exceeds 7.4GB. Stop the
   server first: `pkill -x robot-server`.
2. **Keep swap headroom generous — but never expect swap to buy speed.**
   `/media/jetson/DATA/swapfile2` (8GB) is the swap device; the stock 2GB
   swapfile alone was not enough margin and a real OOM kill was reproduced
   with it. Swap is a safety net against a hard crash, not a performance
   target.

   In particular **swap cannot back GPU memory**: CUDA allocations are
   pinned and non-pageable, so a stage that needs the GPU either gets real
   RAM or silently falls back to the CPU. That is why
   `check_available_memory` warns on a **RAM-only** floor separately from
   its RAM+swap floor, and why the Jetson image's six `zram` devices were
   disabled here (`systemctl disable nvzramconfig`): zram is *compressed
   swap held in RAM*, and it was holding 517MB of physical RAM — enough on
   its own to push TTS off the GPU.

3. **The wake word runs on the CPU, and should stay there.** Its three
   models total ~2.7MB, so the GPU buys nothing, but requesting the CUDA
   provider makes ORT lazily create cuBLAS *and* cuDNN handles whose
   reservations dwarf the models. Under a loaded LLM + TTS that failed with
   `CUDNN failure 4000: CUDNN_STATUS_INTERNAL_ERROR` from `cudnnCreate` and
   killed the entire hands-free loop — the robot stopped answering its wake
   word at all. Measured cost on CPU: ~1% of one core. `wakeword_device` in
   `/config` defaults to `cpu`, unlike every other stage.

4. **Load order is load-bearing, and TTS goes first.** ORT's allocator is
   all-or-nothing: if TTS loads after llama.cpp has taken ~2.5GB it cannot
   get even a 4MB block and falls back to the CPU, which costs ~12x per
   sentence (~2.5s vs ~0.20s). llama.cpp degrades far more gracefully — it
   can leave layers on the CPU — so the rigid allocator is served first.
   Both stages now fall back rather than exiting, and `/api/health` reports
   `tts_device` / `tts_degraded` so a silent downgrade is visible.

5. **The desktop is off.** `systemctl set-default multi-user.target` and
   `gdm` stopped, worth ~290MB. Re-enable with `systemctl start gdm` if you
   need a local GUI; it will not return on its own.

## Testing expectations

- Unit tests per crate for pure logic (sentence chunker, noise-tag filter,
  RAG router threshold logic) — these do not need real models.
- Integration tests behind a `#[ignore]` flag for anything requiring actual
  GGUF/ONNX model files, since those won't be present in CI.

## Build order (recommended phasing)

1. `db` + `api` skeleton (empty routes, Swagger UI serving) — validates the
   web server shell end to end.
2. `asr` + `audio` — get whisper.cpp transcribing mic input to console.
3. `llm` — get llama.cpp streaming tokens to console.
4. `tts` — get Supertonic speaking a hardcoded sentence.
5. Wire `asr → llm → tts` as one streaming pipeline (text chat first, no
   voice) via the `/chat` UI.
6. `wakeword` + `vad` + `orchestrator` state machine — hands-free loop.
7. `rag` — ingestion, preprocessing, router, retrieval.
8. Polish: `/config` UI, barge-in interrupt handling, idle timeout earcon.

Build in this order. Do not attempt the full hands-free loop before the
text-chat pipeline works — it is much easier to debug LLM/TTS streaming
without the wake-word/VAD layer in the way.
