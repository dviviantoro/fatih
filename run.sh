#!/usr/bin/env bash
# Launcher for robot-server. Run with no arguments to see this same
# information again at any time (it always prints — nothing is hidden
# behind --help).
#
# Usage: ./run.sh <mode> [onnx-mode]
#
# A mode must be named explicitly — there is no default. On a robot that
# shares 7.4GB of unified RAM across every model (LLM, ASR, TTS, RAG
# embeddings, wake word), it's too easy to fat-finger a bare `./run.sh` and
# end up running the wrong thing by accident.
#
# Run modes (first argument):
#   all        — web UI + REST/WebSocket API + the hands-free loop. For
#                development, or for talking to the robot from a browser.
#   headless   — the hands-free loop only, nothing else: no HTTP/HTTPS
#                server, no browser UI, no Swagger docs. This is what the
#                robot itself should run — it just does wake word -> listen
#                -> RAG/LLM -> TTS on the physical USB mic/speaker, with no
#                network surface at all.
#   phone-mic  — web UI + REST/WebSocket API, but the physical USB
#                mic/speaker hands-free loop is off. Use this when a phone
#                on the same network is acting as the mic (the /ptt page)
#                and you don't want the robot's own mic also listening for
#                "fatih" at the same time.
#
# Two ONNX Runtime backends for TTS / RAG embeddings / wake word (LLM and
# ASR are unaffected either way — they're accelerated independently via
# llama.cpp/whisper.cpp's own CUDA builds):
#   gpu        (default) CUDA-accelerated, via the ONNX Runtime built by
#                ./scripts/build_onnxruntime_gpu.sh. Falls back to CPU
#                automatically (with a log warning) if that build isn't
#                installed, so this is always safe to leave as the default.
#   cpu        Forces CPU-only ONNX Runtime even if the GPU build is
#                installed — useful to compare speed/behavior against the
#                GPU path, or as a quick fallback if the GPU build ever
#                misbehaves.
#
# Memory: the RAG embedding model no longer loads at startup — it loads on
# first actual use (a knowledge-base query or document upload) and then
# stays resident. If your routine is plain conversation with no documents
# ingested, it never loads at all. See CLAUDE.md's "Memory footprint and
# safety" section for the full picture (what each model costs, the startup
# low-memory check, swap headroom).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

print_info() {
    cat <<'EOF'
===================================================================
 Robot — offline voice assistant platform
===================================================================
 Wake word -> speech-to-text -> RAG-augmented LLM reasoning -> streamed
 text-to-speech, running fully offline on this Jetson. This script is the
 one launcher for all of it — physical hands-free loop, browser UI, and
 phone-as-mic mode are all the same server, just started differently.

Usage: ./run.sh <mode> [onnx-mode]

A mode must be named explicitly — there is no default.

Modes (first argument):
  all        Web UI + REST/WebSocket API + hands-free loop. Use this for
             development, or to reach the robot from a browser
             (chat/voice/phone-mic/hands-free-monitor/knowledge/config
             pages).

  headless   Hands-free loop only — no web server, no UI, no open ports.
             This is what the robot should run in production: wake word
             -> listen -> RAG/LLM -> TTS, driven entirely by the
             physical USB mic/speaker. Stop with Ctrl+C or SIGTERM.

  phone-mic  Web UI + REST/WebSocket API, same as 'all', but the
             physical USB mic/speaker hands-free loop is disabled. Use
             this when your phone (opening the /ptt page, on the same
             Wi-Fi network) is acting as a hold-to-talk portable mic, so
             it isn't competing with the robot's own mic for the same
             conversation.

ONNX Runtime backend (second argument — affects TTS / RAG embeddings /
wake word only; LLM and ASR are always CUDA-accelerated independently
via llama.cpp/whisper.cpp):
  gpu        (default) CUDA-accelerated. Falls back to CPU automatically,
             with a log warning, if the GPU build isn't installed — so
             this is always safe to leave as the default either way.
  cpu        Forces CPU-only, even if the GPU build is installed. Useful
             to A/B compare against the GPU path, or as a quick fallback.

How to use it, once running:
  - Physical robot: just say "fatih" near the mic (any mode except
    phone-mic, where the robot's own mic is intentionally off).
  - Browser: open the printed Web UI URL — /chat (typed), /voice
    (browser mic/speaker), /handsfree (watch the physical loop), /ptt
    (phone as mic), /knowledge (upload documents), /config (settings).
  - Phone mic: open the printed Phone mic URL on a phone on the same
    Wi-Fi and hold the button to talk.

Memory (7.4GB unified RAM total on this board — see CLAUDE.md for the
full breakdown):
  - The RAG embedding model loads lazily on first use, not at startup —
    plain conversation with no documents ingested never pays for it.
  - Startup fails fast with a clear message if available memory is
    already critically low, instead of silently getting OOM-killed deep
    inside model loading.
  - Don't run `cargo build`/`cargo check` while a real instance is
    running — the two competing for memory at once is the single most
    common cause of an OOM kill on this board. Stop it first
    (pkill -x robot-server) before rebuilding.

Examples:
  ./run.sh all                  # full server, GPU-accelerated onnx (default)
  ./run.sh headless             # robot mode, no web server
  ./run.sh all cpu              # full server, force CPU-only onnx
  ./run.sh phone-mic            # web server, phone as mic, robot's own mic off

Environment:
  RUST_LOG   Log verbosity (default: info). E.g. RUST_LOG=debug,orchestrator=trace

For an always-on robot deployment, run this under a process supervisor
(systemd, e.g.) rather than backgrounding it by hand — that gets you
auto-restart-on-crash and auto-start-on-boot for free, plus a memory cap
so a runaway process can't take the whole board down. A minimal unit:

  [Service]
  WorkingDirectory=/home/nvidia/Project/robot
  ExecStart=/home/nvidia/Project/robot/run.sh headless
  Restart=on-failure
  MemoryMax=6G
  OOMPolicy=stop

  [Install]
  WantedBy=multi-user.target
===================================================================
EOF
}

MODE="${1:-}"
ONNX_MODE="${2:-gpu}"

case "$MODE" in
    all | full | ui | web)
        HEADLESS=false
        PHONE_MIC=false
        ;;
    headless | robot | hands-free | handsfree)
        HEADLESS=true
        PHONE_MIC=false
        ;;
    phone-mic | phone | ptt)
        HEADLESS=false
        PHONE_MIC=true
        ;;
    -h | --help | help | "")
        print_info
        exit 0
        ;;
    *)
        echo "Unknown mode: '$MODE' (expected 'all', 'headless', or 'phone-mic' — see ./run.sh --help)" >&2
        exit 1
        ;;
esac

case "$ONNX_MODE" in
    gpu | onnx-gpu | onnx)
        ONNX_CPU_ONLY=false
        ;;
    cpu | onnx-cpu | no-gpu | cpu-onnx)
        ONNX_CPU_ONLY=true
        ;;
    *)
        echo "Unknown onnx-mode: '$ONNX_MODE' (expected 'gpu' or 'cpu' — see ./run.sh --help)" >&2
        exit 1
        ;;
esac

if pgrep -x robot-server >/dev/null 2>&1; then
    echo "robot-server is already running (pid $(pgrep -x robot-server | tr '\n' ' '))." >&2
    echo "Stop it first: pkill -x robot-server" >&2
    exit 1
fi

CONFIG_FILE="config.toml"
CONFIG_NOTE=""
if [ ! -f "$CONFIG_FILE" ]; then
    CONFIG_NOTE=" (will be created from config.example.toml on first run)"
fi

HOST=$(grep -m1 '^host' config.toml 2>/dev/null | sed -E 's/.*"([^"]*)".*/\1/')
PORT=$(grep -m1 '^port' config.toml 2>/dev/null | sed -E 's/[^0-9]*([0-9]+).*/\1/')
TLS_PORT=$(grep -m1 '^tls_port' config.toml 2>/dev/null | sed -E 's/[^0-9]*([0-9]+).*/\1/')
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
TLS_PORT="${TLS_PORT:-8443}"

# Best-effort LAN IP, so phone-mic mode can print a URL that's actually
# reachable from another device instead of just "0.0.0.0" (which only means
# something to the machine itself). Falls back silently if unavailable.
LAN_IP=$(hostname -I 2>/dev/null | awk '{print $1}')

print_info

echo " Mode:        $MODE"
if [ "$HEADLESS" = true ]; then
    echo " Web UI:      disabled — hands-free loop only, no open ports"
else
    echo " Web UI:      http://$HOST:$PORT  (https://$HOST:$TLS_PORT — needed for mic access)"
    echo " Swagger:     http://$HOST:$PORT/swagger-ui"
fi
if [ "$PHONE_MIC" = true ]; then
    echo " Robot mic:   disabled — use your phone as the mic instead"
    if [ -n "$LAN_IP" ]; then
        echo " Phone mic:   https://$LAN_IP:$TLS_PORT/ptt  (open on a phone on the same Wi-Fi)"
    else
        echo " Phone mic:   https://<this-device-ip>:$TLS_PORT/ptt  (open on a phone on the same Wi-Fi)"
    fi
    echo "              First load will warn about the self-signed certificate — accept it to continue."
fi
if [ "$ONNX_CPU_ONLY" = true ]; then
    echo " ONNX (TTS/RAG-embed/wake word): CPU-only (forced — 'cpu' argument given)"
else
    echo " ONNX (TTS/RAG-embed/wake word): GPU-accelerated (CUDA; auto-falls back to CPU if unavailable)"
fi
echo " Config file: ${CONFIG_FILE}${CONFIG_NOTE}"
echo " Log level:   ${RUST_LOG:-info} (override: RUST_LOG=debug ./run.sh $MODE $ONNX_MODE)"
echo " Stop with:   Ctrl+C, or from another shell: pkill -x robot-server"
echo "==================================================================="

if [ "$ONNX_CPU_ONLY" = true ]; then
    export ROBOT_ONNX_CPU_ONLY=1
fi

if [ "$HEADLESS" = true ]; then
    exec cargo run --release --bin robot-server -- --headless
elif [ "$PHONE_MIC" = true ]; then
    exec cargo run --release --bin robot-server -- --phone-mic
else
    exec cargo run --release --bin robot-server
fi
