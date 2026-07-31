# Prompt for Claude Code

Copy everything below the line into Claude Code to start the build.

---

I'm building **Fatih**, a fully offline, Rust-native voice assistant robot
running on a Jetson Orin Nano Super (67 TOPS), at `/home/nvidia/Project`.
`llama.cpp` and `whisper.cpp` are already built there — reuse them, don't
replace them.

I've put six planning documents in `docs/` at the repo root:

- `CLAUDE.md` — project conventions, hard constraints, repo layout, build
  order. **Read this first and follow it for every decision below.**
- `PRD.md` — product requirements, goals, user stories, success criteria.
- `architecture.md` — system architecture, state machine, streaming
  LLM→TTS pipeline design, RAG pipeline, wake-word approach.
- `ui_architecture.md` — web UI structure, pages, WebSocket protocols.
- `database_schema.md` — full SQLite schema with DDL.
- `api_endpoint.md` — REST + WebSocket API reference, Swagger/utoipa setup.
- `openapi.yaml` — baseline OpenAPI spec matching `api_endpoint.md`, target
  shape for the utoipa-generated spec to converge on.

Please:

1. Read all six docs in full before writing any code.
2. Scaffold the Cargo workspace exactly as laid out in `CLAUDE.md`'s repo
   layout section.
3. Build in the phased order specified in `CLAUDE.md` §"Build order" /
   `PRD.md` §8 — do not jump ahead to the hands-free voice loop before the
   text-chat pipeline (ASR→LLM→TTS streaming, no wake word) is working
   end-to-end. Confirm each phase works before moving to the next; tell me
   what to test manually at each checkpoint.
4. Set up the SQLite schema from `database_schema.md` as versioned
   migrations, not a single hand-applied schema file.
5. Implement the API exactly as specified in `api_endpoint.md`, with
   `utoipa` + `utoipa-swagger-ui` so I can browse and test it at
   `/swagger-ui` as soon as the API skeleton exists — this should be one
   of the first things running, even before real model integration, so I
   can verify routes as we go.
6. Implement the streaming LLM→TTS sentence-chunking pipeline exactly as
   described in `architecture.md` §5 — this is the most important part
   for how the finished robot will feel, so don't simplify it down to
   "wait for full generation then synthesize."
7. Implement the RAG router (document-level relevance check before
   chunk-level retrieval) as described in `architecture.md` §6 — I
   specifically don't want it to always inject retrieved context
   regardless of relevance.
8. Implement ASR noise-tag filtering (`[BLANK_AUDIO]`, `[click]`, etc.) as
   described in `architecture.md` §7 before any transcript reaches the LLM
   or the wake-word fuzzy matcher.
9. Use openWakeWord for the wake phrase "fatih" per `architecture.md` §4 —
   the ONNX inference runs in Rust via `ort`; flag clearly if/when I need
   to run the one-time Python training step myself, and give me exact
   commands for that when we get there.
10. Ask me before making any architectural decision not already specified
    in these docs. Don't silently deviate from what's written — if
    something in the docs turns out to be impractical given the actual
    JetPack/CUDA/library versions on this device, stop and tell me the
    conflict rather than quietly working around it.

Start with step 2 (workspace scaffold) and step 5 (API skeleton with
Swagger UI live), then tell me what you've set up before continuing to
Phase 1 of the build order.
