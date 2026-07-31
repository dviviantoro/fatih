# CLAUDE.md — Project Guide for Claude Code

This file orients any coding agent (Claude Code) working in this repository.
Read this first, then `PRD.md`, `architecture.md`, `ui_architecture.md`,
`database_schema.md`, and `api_endpoint.md` before writing code.

## Project in one line

A fully offline, Rust-native voice assistant robot ("Fatih") running on a
Jetson Orin Nano Super (67 TOPS): wake-word detection → speech-to-text →
RAG-augmented LLM reasoning → streamed text-to-speech, plus a local web UI
for chat, hands-free voice, document ingestion, and configuration.

## Hard constraints — do not violate

1. **Rust-first.** All runtime services (wake word, VAD, ASR, LLM, TTS, RAG,
   web server) are Rust binaries/crates. Python is allowed only as an
   offline, one-time tool (e.g. training a custom openWakeWord model) —
   never as a runtime dependency.
2. **Fully offline at runtime.** No cloud API calls for ASR, LLM, TTS, or
   embeddings. Everything must run locally on the Jetson.
3. **Existing binaries to reuse, not replace:**
   - `llama.cpp` already built at `/home/nvidia/Project/llama.cpp`
   - `whisper.cpp` already built at `/home/nvidia/Project/whisper.cpp`
   Bind to these via `llama-cpp-2` / `whisper-rs`, or via their server
   binaries over a local socket if bindings prove unstable on this JetPack
   version — try bindings first.
4. **TTS engine is Supertonic** (ONNX-based, ~66–99M params). Run it via the
   `ort` crate (ONNX Runtime), not a Python subprocess.
5. **Wake word is openWakeWord**, custom-trained on the phrase **"fatih"**.
   Training is offline/Python (one-time). Runtime inference is Rust + `ort`.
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
fatih/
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
├── scripts/                   # one-time Python: wake word training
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
cargo run --release --bin fatih-server
```

Model paths, DB path, and ports are read from `config.toml` at repo root
(created from `config.example.toml` on first run).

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
