# RESOURCE.md — Measured resource profile and optimization analysis

Measured on the actual target board on **2026-08-14**. Every number in the
"Measured" sections comes from a real run of `robot-server` on this Jetson,
not from estimates. Where a figure is projected rather than measured it is
labelled **(projected)**.

Companion to `CLAUDE.md`'s "Memory footprint and safety" section — this
document supersedes the approximate per-component figures there (see
[§8 Findings](#8-findings), item F3).

---

## 1. TL;DR

| Question | Answer |
|---|---|
| Steady-state memory | **~4.5 GB** (3.6 GB `robot-server` + 0.8–1.0 GB `whisper-server`) |
| Startup time | **9.25 s** to listening (warm page cache) |
| Idle cost | Memory only — **0% GPU, 5.6 W**, no CPU |
| Warm chat turn | **1.2–1.7 s** |
| First chat turn after boot | **1.6 s** (was 10.1 s — F2 fixed) |
| Document ingestion | **~15 s per chunk**, GPU-bound, ~0 MB extra RAM (was 21.3 s — F1 fixed) |
| Biggest problem found | **~2/3 of ingestion compute was discarded** by a decode bug — **fixed** (F1) |
| Both fixed by | A repetition penalty + background warm-up (see F1/F2) |
| Best model upgrade | ASR `small` → `large-v3-turbo-q5_0` (+91 MB RAM, +0.86 s/utterance) |

The board is **not memory-starved at idle** but has little headroom: at
steady state ~4.5 GB of 7.4 GB is resident before the OS, the web UI, or
anything else. It *is* compute-bound during ingestion (81% sustained GPU,
16.3 W, 66.6 °C).

---

## 2. Test setup and caveats

- Binary: `target/release/robot-server`, built 2026-08-07, run as
  `--phone-mic` (no physical mic attached to this unit).
- Run from an **isolated directory** on ports 8081/8444/8091 with a **copy**
  of `data/robot.db`, because port 8080 was held by an unrelated project and
  to avoid polluting the real database. Model files were the real ones
  (symlinked), so all model figures are exact.
- Sampling: 0.5 s interval for per-process RSS (`ps`) and system memory
  (`free`); 1 s interval for GPU/power/thermal (`tegrastats`).

**Caveats you must read before trusting the system-wide numbers:**

1. **The board was shared during measurement.** An unrelated project's
   `ai-server` (~356 MB), `qdrant`, `mongod`, and a VS Code server were all
   resident. **Per-process RSS for `robot-server` / `whisper-server` is
   accurate**; system-wide "available memory" and swap figures are
   *pessimistic* versus a dedicated robot deployment.
2. **Startup was measured with a warm page cache.** A true cold boot must
   additionally read ~2.9 GB of model files from NVMe, so first-boot startup
   will be materially slower than the 9.25 s reported here.
3. Diffusion-step and threshold sensitivity were **not** swept — those are
   listed as proposed experiments, not results.
4. TTS synthesis was measured with the standalone `tts-console-test` binary,
   because `/api/chat` is text-only and never invokes TTS.

---

## 3. Hardware

| Item | Value |
|---|---|
| Board | NVIDIA Jetson Orin Nano Engineering Reference Dev Kit **Super** (tegra234) |
| JetPack / L4T | R39, revision 2.0 (kernel `6.8.12-1021-tegra`) |
| CPU | 6 × Cortex-A78AE, max 1.728 GHz |
| GPU | Ampere, compute capability **8.7**, **unified memory with the CPU** |
| RAM | **7546 MB total** (~7.4 GiB), shared CPU+GPU |
| Swap | **14 GB** — `/swapfile` 2 GB + `/swapfile2` 12 GB |
| Power mode | **25 W** (`nvpmodel` mode 1) |
| Disk | 227 GB NVMe, 53 GB free |

Unified memory is the single fact that governs everything below: every byte
a model puts "on the GPU" is a byte taken from the same 7.4 GB pool.

---

## 4. Model inventory (on disk)

| Component | File | Size |
|---|---|---|
| LLM | `models/llm/model.gguf` | **2007.4 MB** |
| ASR (active) | `models/asr/small.bin` | **465.0 MB** |
| ASR (spare) | `models/asr/base.bin` | 141.1 MB |
| TTS | `models/tts/onnx/vector_estimator.onnx` | 244.7 MB |
| TTS | `models/tts/onnx/vocoder.onnx` | 96.7 MB |
| TTS | `models/tts/onnx/text_encoder.onnx` | 34.7 MB |
| TTS | `models/tts/onnx/duration_predictor.onnx` | 3.5 MB |
| TTS | *(4 files total)* | **379.6 MB** |
| Embeddings | `models/embedding/model.onnx` | **448.5 MB** |
| Wake word | 3 active ONNX graphs (melspec + embedding + classifier) | ~2.7 MB |
| **Total** | | **~3.3 GB** |

**LLM architecture** (read from the GGUF header): `qwen2`,
Qwen2.5-3B-Instruct, Q4_K_M, **36 layers**, 16 attention heads / **2 KV
heads** (GQA), embedding dim 2048, `n_ctx_train` 32768.

Loaded with `n_ctx = 4096`, `n_batch = 4096`, `n_gpu_layers = 999`
([`crates/api/src/main.rs:359-363`](crates/api/src/main.rs#L359-L363)).
With 2 KV heads × 128 head-dim × 36 layers, the f16 KV cache is
**≈144 MiB** at 4096 tokens — small relative to the ~2 GB of weights, so
context-window trimming is *not* a meaningful memory lever here.

---

## 5. What loads when

| Component | When | Where |
|---|---|---|
| LLM (`llama-cpp-2`) | eagerly at startup | [`main.rs:359`](crates/api/src/main.rs#L359) |
| ASR (`whisper-server` **subprocess**) | eagerly at startup | [`main.rs:385`](crates/api/src/main.rs#L385) |
| TTS (4 ONNX sessions) | eagerly at startup | [`main.rs:398`](crates/api/src/main.rs#L398) |
| RAG index (from SQLite) | eagerly at startup | [`main.rs:438`](crates/api/src/main.rs#L438) |
| Embeddings | **lazily, first use** | [`main.rs:429`](crates/api/src/main.rs#L429) |
| Wake word (3 ONNX) | when a hands-free loop starts | [`orchestrator`](crates/orchestrator/src/lib.rs) |

"Lazily" is misleading in practice — see **F2** below.

---

## 6. Measured: memory, GPU, power by phase

`robot` = `robot-server` RSS; `whisper` = the `whisper-server` subprocess.
All MB.

| Phase | robot avg | robot peak | whisper | **total peak** | GPU avg | GPU peak | power avg | temp peak |
|---|---|---|---|---|---|---|---|---|
| baseline (server down) | 0 | 0 | 0 | 0 | 0% | 0% | 5.56 W | 54.6 °C |
| **startup** (9.2 s) | 2416 | **4201** | 976 | 4557 | 2% | 21% | 6.45 W | 54.8 °C |
| **idle** | 3554 | 3583 | 976 | 4559 | **0%** | 0% | **5.63 W** | 54.7 °C |
| **chat** (LLM) | 3576 | 3735 | 895 | 4490 | 42% | 99% | 10.33 W | 58.7 °C |
| idle after chat | 3719 | 3722 | 755 | 4477 | 9% | 99% | 5.90 W | 57.9 °C |
| **ingest** | 3744 | 3752 | 755 | 4507 | **81%** | 99% | **16.28 W** | **66.6 °C** |
| idle after ingest | 3752 | 3752 | 755 | 4507 | 5% | 99% | 5.31 W | 63.3 °C |
| **RAG query** | 3755 | 3757 | 755 | 4512 | 79% | 99% | 14.83 W | 64.6 °C |
| idle final | 3757 | 3757 | 755 | 4512 | 0% | 0% | 4.91 W | 61.2 °C |

Key reads:

- **Steady state ≈ 4.5 GB.** It creeps upward across the run (4490 → 4512 MB)
  but does not grow with workload — ingestion added only **14 MB**.
- **Idle is genuinely free on compute**: 0% GPU, 5.6 W. Idle costs *memory*,
  nothing else. There is no idle-time optimization to make.
- **Ingestion is the thermal/power peak**, not chat: 81% sustained GPU,
  16.3 W, 66.6 °C.
- `robot-server`'s peak RSS during **startup (4201 MB)** exceeds its steady
  state (3583 MB) — a transient ~600 MB spike while llama.cpp maps and
  uploads weights. **Startup, not inference, is the memory high-water mark.**

### Startup attribution (correlating RSS against the server's own log)

| Milestone | robot RSS | Δ | elapsed |
|---|---|---|---|
| process start | 121 MB | — | 0.00 s |
| LLM loaded | 2603 MB | **+2482 MB** | 4.27 s |
| ASR ready | 2543 MB | +814 MB *(separate process)* | 6.30 s |
| TTS loaded | 3581 MB | **+1038 MB** | 9.06 s |
| RAG index + TLS | 3581 MB | +0 MB | 9.24 s |
| **listening** | **3581 MB** | | **9.25 s** |
| embedder (first chat) | 3589 MB | +107 MB net | +6.53 s |

The **+1038 MB for TTS** includes one-time ONNX Runtime + CUDA
execution-provider context creation, since TTS is the first `ort` consumer
in the process; the wake-word and embedding sessions reuse it later. TTS
weights are only 379.6 MB, so **~650 MB is ORT/CUDA runtime overhead** —
which is why the embedder later costs only +107 MB net despite a 448 MB file.

---

## 7. Measured: latency by stage

| Stage | Measurement |
|---|---|
| **Startup** | **9.25 s** warm (LLM 4.27 s, ASR 2.03 s, TTS 2.76 s, index 0.18 s) |
| **Chat, first after boot** | **10.13 s** ← includes 6.53 s embedder load + LLM warmup |
| **Chat, warm** | **1.23 s**, **1.73 s** |
| **RAG query** | **5.01 s** |
| **Ingest** | **63.9 s** for a 2-chunk document = **21.3 s per LLM extraction call** |
| **ASR** (`small`, warm) | **0.73 s** for 4.41 s audio → **RTF 0.17**; RSS 979 → 1134 MB |
| **TTS** load | **1.85 s** |
| **TTS** synthesis | **~1.0 s fixed** + marginal: 0.97 s / 1.01 s / 1.19 s for 6 / 37 / 116 chars |

**TTS has a ~1.0 s fixed cost per call regardless of text length**
(RTF 0.75 for a single word, falling to 0.16 for a long sentence). That
fixed cost is the floor on time-to-first-audio in the streaming pipeline —
chunking the first sentence shorter cannot get below it, so there is no
benefit to emitting a very short first chunk.

### Ingestion scaling (projected from the measured 21.3 s/call)

Chunking is 500 words with 50 overlap ([`rag/src/lib.rs:287`](crates/rag/src/lib.rs#L287)),
i.e. ~450 new words per chunk, and the loop is **strictly serial**
([`rag/src/lib.rs:307-331`](crates/rag/src/lib.rs#L307-L331)) with one LLM
call per chunk plus one document-level call.

| Document size | Chunks | Projected ingest time |
|---|---|---|
| ~4.5k words | 10 | **~3.9 min** |
| ~22.5k words (≈50 pages) | 50 | **~18.1 min** |
| ~90k words (≈a book) | 200 | **~71 min** |

---

## 8. Findings

### F1 — ~2/3 of ingestion compute is discarded — **FIXED 2026-08-16**

Both chunks of the test document stored **empty** summary, topics, and
entities, despite costing 21.3 s each. The server log shows why: the
extraction model enters a **degenerate repetition loop** —

```
WARN failed to parse chunk metadata JSON from LLM; using empty metadata
raw={"entities": [{"text": "INT8", "label": "MONEY"}, {"text": "INT8",
"label": "MONEY"}, {"text": "INT8", "label": "MONEY"}, ...
```

— repeating one entity until it hits the 512-token cap. The JSON never
closes, so `extract_json_object` (which requires balanced braces) returns
`None` and the entire result is thrown away
([`rag/src/ingest.rs:121-131`](crates/rag/src/ingest.rs#L121-L131)).

**Root cause:** the sampler chain was `temp(0.7) → top_p(0.9) → dist(seed)`
with **no repetition penalty**.

**Fix and re-measurement.** A `penalties` sampler now runs first on raw
logits, extraction uses a dedicated `GenerationConfig::for_json_extraction()`
(penalty 1.25 over a 256-token window, cap lowered 512 → 320, temperature
0.2), and `salvage_json_object` repairs a truncated object rather than
discarding it. Re-measured on the same document:

| | before | after |
|---|---|---|
| chunks with empty metadata | **2 / 2** | **0 / 2** |
| ingest time (2 chunks) | 63.9 s | **30.9 s** |
| JSON parse failures | every chunk | **0** |

Ingestion is now both **2× faster and actually produces output** — faster
because generation stops at EOS instead of running to the token cap.

The failure is silent by design (a per-chunk failure isn't meant to fail the
document), so this can run in production indefinitely without anyone
noticing: retrieval still works from chunk text + embeddings, but the entire
NER/topics/summary feature — and two thirds of every ingestion's runtime —
produces nothing. `GET /api/documents/{id}/extracted` returns empty results.

### F2 — The "lazy" embedder fired on the first *chat* — **FIXED 2026-08-16**

`build_context` short-circuits only when the index is **empty**
([`rag/src/lib.rs:208`](crates/rag/src/lib.rs#L208)). Once *any* document
exists, **every** chat turn embeds the query to decide routing — so the
"lazy" model loads on the user's **first interaction**, costing **6.53 s**.
Measured: chat #1 = 10.13 s, chat #2 = 1.23 s.

For a voice assistant this is the worst possible moment to spend 6.5 s: it
lands on the first thing the user says after boot.

**Fix and re-measurement.** `spawn_warmup` now loads the embedding model and
runs a 1-token LLM decode in the background right after the server starts
listening, while the GPU is otherwise idle. The laziness benefit is kept for
a robot with no documents — that case still never loads the embedder.

| | before | after |
|---|---|---|
| first chat after boot | **10.13 s** | **1.59 s** |
| second chat | 1.23 s | 1.52 s |

Startup-to-listening is unchanged (8.4 s) because warm-up runs *after* the
listener is up: embedder 3.4 s, LLM 0.26 s, both off the critical path.

### F3 — TTS memory is ~2× what `CLAUDE.md` documents

`CLAUDE.md` lists TTS at ~0.5 GB and RAG embeddings at ~0.5–0.7 GB.
Measured: **TTS +1038 MB** — roughly double the documented figure. The extra
cost is the shared ORT/CUDA context, attributed to whichever component loads
first (TTS), rather than to TTS weights themselves (379.6 MB).

The embedder's **+107 MB net** figure is the weakest number in this
document and should not be quoted as its true footprint: it was sampled
while the kernel was reclaiming pages under pressure (the `whisper-server`
subprocess dropped 141 MB over the same window), so the measurement is
confounded. What it does establish is that the embedder is **far cheaper
than its 448 MB file suggests**, because it reuses the CUDA context TTS
already paid for. `CLAUDE.md`'s table should be corrected for TTS; the
embedder line needs a clean re-measurement on an idle board.

### F4 — RAG retrieval missed a document that directly answers the query

The RAG query returned `used_rag: false, sources: []` for *"According to the
uploaded document, what is the memory footprint of the LLM?"* — against a
document whose stored summary literally discusses the LLM's memory
footprint. Document-level routing did not clear the similarity threshold.

Contributing factor: routing compares the query against the **LLM-generated
document summary** embedding. Because F1 emptied every chunk summary, the
document summary was synthesized from raw-text prefixes instead
([`rag/src/lib.rs:326-330`](crates/rag/src/lib.rs#L326-L330)) — so **F1
degrades retrieval quality too**, not just metadata. Fix F1 before tuning
thresholds.

### F5 — Memory pressure is real on a shared board

System swap-in-use grew from 2681 MB to **4520 MB** during the run, and
available memory fell to **187 MB** at one point. On a *dedicated* robot
(without the other projects resident) this would be far healthier — but it
confirms there is no room to add a second large model without removing one.

### F6 — ONNX graphs are partly falling back to CPU

Startup logs, for the TTS sessions:

```
WARN 12 Memcpy nodes are added to the graph main_graph for CUDAExecutionProvider.
     It might have negative impact on performance
WARN 24 Memcpy nodes are added to the graph main_graph for CUDAExecutionProvider.
WARN Some nodes were not assigned to the preferred execution providers
```

Some operators run on CPU with host↔device copies between them. The CUDA
build is working, but not every node is landing on the GPU.

### F7 — Minor: `tts-console-test` aborts on exit

`corrupted double-linked list` / `Aborted (core dumped)` **after** writing
correct output, on every run — an ORT/CUDA teardown fault. Harmless to
measurements (audio is already written) and it does not affect
`robot-server`'s normal SIGTERM path, but it is a latent double-free worth
tracking.

---

## 9. Optimization recommendations

Ordered by (value ÷ effort). Tier 1 changes no models and adds no memory.

### Tier 1 — free wins

**O1. Add a repetition penalty to the sampler.** Fixes F1.
`LlamaSampler::penalties(last_n, repeat, freq, present)` is available in
llama-cpp-2 0.1.152 and is simply absent from the chain. Insert it before
`dist` in [`llm/src/lib.rs:237`](crates/llm/src/lib.rs#L237). A
`DRY` sampler (`LlamaSampler::dry`) is also available and is specifically
designed to suppress this failure mode.
→ *Recovers two-thirds of all ingestion time, and repairs NER/topics and
(via F4) retrieval quality.*

**O2. Constrain extraction decoding with a GBNF grammar.** `LlamaSampler::grammar(model, gbnf, root)`
is available. Forcing the extraction call to emit only schema-valid JSON makes
the parse failure in F1 *structurally impossible* rather than merely less
likely, and lets generation stop as soon as the object closes.
→ *Strictly better than O1 for the extraction path; do both — O1 for all
generation, O2 for extraction specifically.*

**O3. Salvage truncated JSON.** `extract_json_object` currently returns
`None` on any unbalanced brace, discarding a response that may be 95%
complete. Closing open braces/brackets before parsing turns a total loss
into a partial success. Cheap defensive fix, independent of O1/O2.

**O4. Warm the embedder (and the LLM) in a background task at startup.**
Fixes F2. Kick off a dummy `embed("")` and a 1-token LLM decode right after
the server starts listening. Startup is already dominated by model loading
and the GPU is idle at that point, so this is close to free — and it moves
6.5 s off the user's first utterance.
→ *First-turn latency 10.1 s → ~1.5 s (projected).*

**O5. Lower `max_tokens` for extraction calls.** `GenerationConfig::default()`
allows 512 tokens ([`llm/src/lib.rs:60`](crates/llm/src/lib.rs#L60)); the
extraction schema needs ~150–200. Capping it bounds the cost of a runaway
generation. Insurance, not a fix — apply with O1/O2.

**O6. Use `embed_batch` for ingestion.** The ingest loop calls `embed()` once
per chunk ([`rag/src/lib.rs:310`](crates/rag/src/lib.rs#L310)) even though
`SharedEmbeddingEngine::embed_batch` exists and is currently used only by a
console test. Minor next to the LLM cost, but free.

**O7. Add a "fast ingest" mode that skips per-chunk LLM extraction.** Even
with O1/O2, extraction is ~2/3 of ingestion (≈18 min for a 50-page PDF).
Retrieval only needs chunk **text + embedding**; NER/topics/summary are
metadata for the knowledge UI. A config toggle would cut a 50-chunk document
from ~18 min to **seconds**.
→ *Biggest single latency win available for ingestion.*

### Tier 2 — model swaps (verified availability and size)

**O8. ASR: `small` → `large-v3-turbo-q5_0`.** *Recommended.*

Measured on this board with the same 4.41 s clip:

| Model | File | RSS (loaded → after inference) | Wall | RTF |
|---|---|---|---|---|
| `small.bin` (current) | 465 MB | 979 → 1134 MB | 0.73 s | **0.17** |
| **`large-v3-turbo-q5_0`** | **547 MB** | **1070 → 1222 MB** | **1.59 s** | **0.36** |
| `large-v3-turbo` (f16) | 1549 MB | 2068 → 2232 MB | 1.89 s | 0.43 |

All three measured on this board with the same 4.41 s clip. The f16 turbo is
a **+1.1 GB** regression in RAM — too expensive here. The q5_0 quantization
costs only **+91 MB RSS** over the current `small` while being a
`large-v3`-class model, and stays comfortably real-time at RTF 0.36.

**The honest trade is latency, not memory: +0.86 s on every utterance**
(0.73 s → 1.59 s). Against a warm turn of 1.2–1.7 s that is a real
regression in conversational feel, so adopt it only if transcription
accuracy is currently the weak link — which it most likely is for the
non-English languages the project targets (Indonesian, Arabic), where
`small` is weakest. Note that O4's warm-up and O1's ingestion fix both buy
back more time than this costs.

Both engines are already built with CUDA + flash attention
(`GGML_CUDA=ON`, `GGML_CUDA_FA=ON`), so no rebuild is needed.

**All three models are installed in `models/asr/` and selectable from
`/config` → Models → "Speech-to-text model"**, so this can be A/B'd directly:
pick one, restart `robot-server`, talk to it. The dropdown lists every `.bin`
in that directory with its file size, and the selection is stored in
`app_config.asr_model_path` (empty = fall back to `config.toml`). Like the
LLM and embedding pickers it is **restart-only** — the `whisper-server`
subprocess is spawned once at startup with its model already chosen.

**O9. Embeddings: use the quantized ONNX model.** `model_quantized.onnx` is
**112 MB** versus the current 448 MB `model.onnx` (verified on the Hugging
Face repo already referenced in `README.md`). Given the measured +107 MB net
RSS, expect a smaller RAM saving than the file-size delta suggests, but it
also cuts the **6.53 s** load time that O4 has to hide.

**O10. LLM: leave Qwen2.5-3B alone, or move deliberately.** At 2482 MB it is
the largest single consumer, and warm chat is already 1.2–1.7 s.

| Option | Q4_K_M size | Trade |
|---|---|---|
| Qwen2.5-3B-Instruct *(current)* | 2007 MB | baseline |
| **Qwen3-4B-Instruct-2507** | **2382 MB** | +375 MB, notably stronger instruction-following — would help F1's JSON reliability |
| **Qwen3-1.7B** | **1056 MB** | **−950 MB**, faster; weaker reasoning |

Recommendation: **do not upgrade the LLM to buy ingestion quality** — fix
F1 with O1/O2 first, which is free. Qwen3-1.7B is the option worth testing
if you need ~1 GB back to afford O8 plus headroom; Qwen3-4B only if chat
quality is the binding constraint and ASR stays on `small`.

### Tier 3 — deeper work

**O11. Tune the ORT CUDA arena to reclaim part of the ~650 MB overhead.**
The `ort` session builders in `tts`/`rag`/`wakeword` take
`CUDA::default()` ([`tts/src/lib.rs:33`](crates/tts/src/lib.rs#L33)). The
CUDA EP's default arena is generous; setting an explicit memory limit and
`arena_extend_strategy = kSameAsRequested` typically recovers a large share
of it. Worth an experiment before considering any model downgrade — it is
potentially the largest memory saving in this document that costs no quality
at all.

**O12. Investigate the CPU-fallback nodes (F6).** The Memcpy-node warnings
identify specific operators bouncing between host and device. Resolving them
would speed up TTS without changing the model.

**O13. Sweep TTS diffusion steps.** `TTS_STEPS = 8`
([`orchestrator/src/lib.rs:746`](crates/orchestrator/src/lib.rs#L746)) is
hardcoded. Since the vector estimator (244.7 MB, the largest TTS graph) runs
once per step, 8 → 6 or 4 should reduce the ~1.0 s fixed synthesis cost
roughly proportionally. **Untested** — needs an A/B listen for quality.

**O14. Re-tune RAG thresholds after fixing F1.** F4's miss should be
re-measured once chunk summaries are populated; tuning thresholds against
today's empty-metadata index would tune against a bug.

### Not recommended

- **Reducing `n_ctx`** — the KV cache is only ~144 MiB thanks to 2-KV-head
  GQA; you would lose context for almost no memory.
- **Idle-time optimizations** — idle is already 0% GPU and 5.6 W.
- **Optimizing chat latency** — 1.2–1.7 s warm is fine; the real problem is
  the first-turn cliff (O4), not the steady state.

---

## 10. Suggested order of work

1. **O1 + O3** (repetition penalty, tolerant JSON) — hours, recovers ~2/3 of
   ingestion time and fixes a silent data-quality bug.
2. **O4** (warm models at startup) — hours, removes a 6.5 s cliff from the
   first thing the user says.
3. **O2 + O5** (grammar-constrained extraction, token cap) — makes F1
   structurally impossible.
4. **O7** (fast-ingest toggle) — the large remaining ingestion win.
5. **O8** (ASR → `large-v3-turbo-q5_0`) — measure on-device before adopting.
6. **O11** (ORT arena tuning) — highest-upside memory experiment.
7. **O14** (re-tune RAG thresholds) — only after 1–3 land.

---

## 11. Watching this live (`/monitor`)

The numbers in this document are a one-off measurement run. For the live
version, `robot-server` serves a **`/monitor`** page: aggregate and per-core
CPU, GPU busy percentage and clock, memory and swap, the three INA3221 power
rails, every thermal zone, and per-process memory/CPU for `robot-server` and
`whisper-server`.

It reads `/proc` and `/sys` directly (no `tegrastats`/`jtop` subprocess), and
a single background task samples once a second into a shared snapshot that
`GET /api/system` hands out — so watching it costs essentially nothing, which
matters given §6 shows how little headroom there is.

Useful things it makes obvious at a glance:

- **GPU clock** idles at 306 MHz and boosts to 918 MHz — an immediate check
  that ONNX work is really on the GPU rather than silently on CPU (§F6).
- **Memory available** is the number that predicts an OOM here, not "free".
- **Per-process split** shows the LLM/TTS side (`robot-server`) against ASR
  (`whisper-server`) separately, which is what makes an ASR model swap (O8)
  measurable without any external tooling.

## 12. Reproducing these measurements

The harness sampled `ps`/`free` at 0.5 s and `tegrastats` at 1 s while
driving `/api/health`, `/api/chat`, and `/api/documents` through scripted
phases, tagging each sample with the active phase; startup attribution came
from correlating sample timestamps against `robot-server`'s own log lines.

To re-run, remember the two rules from `CLAUDE.md`: **stop the server before
building** (`pkill -x robot-server`), and never build while it is loaded —
a concurrent `cargo build` was the cause of the memory contention observed
at the start of this session.

Verify a like-for-like comparison with:

```bash
free -m; swapon --show                 # memory + swap headroom
tegrastats --interval 1000             # GPU %, RAM, power, temps
ps -o rss=,%cpu= -p "$(pgrep -x robot-server)"
ps -o rss= -p "$(pgrep -x whisper-server)"
```
