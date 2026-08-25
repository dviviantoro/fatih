#!/usr/bin/env bash
# Launcher for robot-server.
#
#   ./run.sh all         web UI + voice
#   ./run.sh headless    voice only, no web server
#   ./run.sh phone-mic   web UI, phone as the mic
#   ./run.sh info        full documentation
#
# Run ./run.sh with no arguments for a short usage summary.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# ------------------------------------------------------------------
# Short usage — what you see by default. Keep this scannable; anything
# that needs a paragraph belongs in `print_info` instead.
# ------------------------------------------------------------------
print_usage() {
    cat <<'EOF'

  Robot — offline voice assistant

  Usage:  ./run.sh <mode> [gpu|cpu]

  Modes
    all         Web UI + voice.        Use this for development.
    headless    Voice only, no web.    Use this on the robot itself.
    phone-mic   Web UI, phone as mic.  Robot's own mic stays off.

  Examples
    ./run.sh all              start everything
    ./run.sh headless         robot mode
    ./run.sh all cpu          force CPU-only ONNX (slower, for debugging)

  Full documentation:  ./run.sh info

EOF
}

# ------------------------------------------------------------------
# Everything else. Only shown on `./run.sh info`.
# ------------------------------------------------------------------
print_info() {
    cat <<'EOF'
===================================================================
 Robot — offline voice assistant platform
===================================================================

 Wake word -> speech-to-text -> RAG-augmented LLM -> streamed
 text-to-speech, running fully offline on this Jetson. The physical
 hands-free loop, the browser UI and phone-as-mic mode are all the
 same server, just started differently.

-------------------------------------------------------------------
 MODES (first argument, required)
-------------------------------------------------------------------

 all         Web UI + REST/WebSocket API + the physical hands-free
             loop. Use this for development, or to reach the robot
             from a browser.

 headless    The hands-free loop only — no web server, no UI, no
             Swagger, no open ports. This is what the robot should
             run in production: wake word -> listen -> RAG/LLM ->
             speak, driven entirely by the USB mic and speaker.
             Stop with Ctrl+C or SIGTERM.

 phone-mic   Same as 'all', but the physical USB mic/speaker loop is
             disabled. Use this when your phone (on the /ptt page,
             same Wi-Fi) is acting as a hold-to-talk mic, so it isn't
             competing with the robot's own mic for the conversation.

 A mode must be named explicitly — there is no default. On a board
 that shares 7.4GB of RAM across every model, it is too easy to
 fat-finger a bare ./run.sh and start the wrong thing.

-------------------------------------------------------------------
 ONNX BACKEND (second argument, optional — default: gpu)
-------------------------------------------------------------------

 Affects text-to-speech, RAG embeddings and the wake word only. The
 LLM and speech-to-text are accelerated separately, via llama.cpp's
 and whisper.cpp's own CUDA builds, and are unaffected either way.

 gpu   (default) CUDA-accelerated. Falls back to CPU automatically,
       with a log warning, if the CUDA-enabled ONNX Runtime isn't
       installed — so this is always safe to leave alone.
 cpu   Force CPU-only even when the GPU build is present. Useful to
       A/B against the GPU path, or as a quick fallback.

 See CLAUDE.md's "GPU acceleration" section and
 scripts/build_onnxruntime_gpu.sh for how the CUDA build is produced.

-------------------------------------------------------------------
 ONCE IT IS RUNNING
-------------------------------------------------------------------

 Physical robot   Say the wake word near the mic. Works in every
                  mode except phone-mic, where the robot's own mic
                  is intentionally off.

 Browser          Open the printed Web UI URL:
                    /chat        typed conversation
                    /headless    physical mic/speaker loop, live activity
                    /voice       browser mic + speaker (not in the nav menu)
                    /ptt         phone as a hold-to-talk mic (not in the nav menu)
                    /knowledge   upload documents for RAG
                    /config      settings (voice, prompts, wake word)
                    /monitor     live CPU/GPU/memory/power
                    /swagger-ui  interactive REST API docs

 Phone mic        Open the printed Phone mic URL on a phone on the
                  same Wi-Fi and hold the button to talk. The first
                  load warns about the self-signed certificate —
                  accept it to continue. Mic access requires HTTPS,
                  which is why that URL is https://.

-------------------------------------------------------------------
 MEMORY (7.4GB shared between CPU and GPU — see CLAUDE.md)
-------------------------------------------------------------------

 - GPU allocations come out of genuinely free RAM and cannot reclaim
   page cache. A recent build can leave several GB cached, which
   makes model loading fail with "cudaMalloc failed: out of memory"
   even though `free -h` reports plenty "available". If startup
   fails that way, reclaim it first:
       sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
   This script warns you when free memory looks too low.

 - Never run `cargo build`/`cargo check` while a server is running.
   Stop it first:  pkill -x robot-server

 - The RAG embedding model loads lazily on first use, not at
   startup, so plain conversation with no documents never pays for
   it.

-------------------------------------------------------------------
 ENVIRONMENT
-------------------------------------------------------------------

 RUST_LOG   Log verbosity (default: info).
            e.g. RUST_LOG=debug,orchestrator=trace ./run.sh all

-------------------------------------------------------------------
 RUNNING AS A SERVICE
-------------------------------------------------------------------

 For an always-on deployment use a process supervisor rather than
 backgrounding this by hand — that gets auto-restart, start-on-boot
 and a memory cap for free. A minimal systemd unit:

   [Service]
   WorkingDirectory=/media/jetson/DATA/robot
   ExecStart=/media/jetson/DATA/robot/run.sh headless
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
    info | --info | details | docs)
        print_info
        exit 0
        ;;
    -h | --help | help | "")
        print_usage
        exit 0
        ;;
    *)
        echo "Unknown mode: '$MODE'" >&2
        echo "Expected 'all', 'headless' or 'phone-mic'. Run ./run.sh for usage." >&2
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
        echo "Unknown ONNX backend: '$ONNX_MODE' (expected 'gpu' or 'cpu')." >&2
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
    CONFIG_NOTE="  (created from config.example.toml on first run)"
fi

# `|| true` because grep exits non-zero when config.toml doesn't exist yet,
# and `set -o pipefail` + `set -e` would otherwise kill the script here —
# silently, before anything is printed, on the very first run.
HOST=$(grep -m1 '^host' config.toml 2>/dev/null | sed -E 's/.*"([^"]*)".*/\1/' || true)
PORT=$(grep -m1 '^port' config.toml 2>/dev/null | sed -E 's/[^0-9]*([0-9]+).*/\1/' || true)
TLS_PORT=$(grep -m1 '^tls_port' config.toml 2>/dev/null | sed -E 's/[^0-9]*([0-9]+).*/\1/' || true)
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
TLS_PORT="${TLS_PORT:-8443}"

# Best-effort LAN IP so phone-mic mode prints a URL another device can
# actually open, rather than 0.0.0.0.
LAN_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || true)

echo
echo "==================================================================="
echo " Mode:      $MODE"
if [ "$HEADLESS" = true ]; then
    echo " Web UI:    disabled (headless)"
else
    echo " Web UI:    http://$HOST:$PORT     (Swagger: /swagger-ui)"
    echo " HTTPS:     https://$HOST:$TLS_PORT   (needed for browser mic)"
fi
if [ "$PHONE_MIC" = true ]; then
    if [ -n "$LAN_IP" ]; then
        echo " Phone mic: https://$LAN_IP:$TLS_PORT/ptt"
    else
        echo " Phone mic: https://<this-device-ip>:$TLS_PORT/ptt"
    fi
    echo " Robot mic: off (phone-mic mode)"
fi
if [ "$ONNX_CPU_ONLY" = true ]; then
    echo " ONNX:      CPU-only (forced)"
else
    echo " ONNX:      GPU (falls back to CPU automatically)"
fi
echo " Config:    ${CONFIG_FILE}${CONFIG_NOTE}"
echo " Stop:      Ctrl+C"
echo "==================================================================="

if [ "$ONNX_CPU_ONLY" = true ]; then
    export ROBOT_ONNX_CPU_ONLY=1
fi

# Build *before* reclaiming page cache, not `cargo run` (which bundles
# compile-then-execute into one step). A rebuild — anything after a source
# change, i.e. routinely during development — takes minutes and itself
# refills page cache substantially (reading .rlib files, writing objects),
# so reclaiming before the build left a stale reclaim by the time the LLM
# actually asked the GPU for memory: a real "startup memory headroom check:
# mem_available_mb=4940" immediately followed by "cudaMalloc failed: out of
# memory" was reproduced this way. Building first and reclaiming right
# before `exec`ing the already-built binary closes that gap.
echo " Building..."
cargo build --release --bin robot-server

# The GPU allocates from genuinely free memory and cannot reclaim page cache,
# so a cache left full by a recent build shows up as a confusing CUDA
# out-of-memory error partway through model loading — the models are fine, the
# pages just aren't handed back in time. Reclaiming makes startup
# deterministic instead of depending on what was built recently.
# 4000MiB, not the ~2.5GB the models nominally need: the GPU wants large
# contiguous blocks (the weights alone are one ~1.9GB allocation) and a
# fragmented pool fails well before the totals say it should. Measured on this
# board: 3.0GiB free still failed on the weights; ~4.9GiB succeeds.
FREE_MIB=$(awk '/^MemFree:/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 9999)
if [ "$FREE_MIB" -lt 4000 ]; then
    echo " Reclaiming page cache (${FREE_MIB}MiB free, want ~4000MiB)..."
    sync
    # Scoped NOPASSWD rule in /etc/sudoers.d/robot-drop-caches. If it isn't
    # installed sudo would prompt, so `-n` fails fast and we say what to do
    # rather than blocking a launch that may still succeed.
    if echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; then
        echo " Now $(awk '/^MemFree:/ {print int($2/1024)}' /proc/meminfo)MiB free."
    else
        echo " ! Could not reclaim automatically. If startup fails, run:"
        echo "     sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'"
    fi
    echo
fi

if [ "$HEADLESS" = true ]; then
    exec target/release/robot-server --headless
elif [ "$PHONE_MIC" = true ]; then
    exec target/release/robot-server --phone-mic
else
    exec target/release/robot-server
fi
