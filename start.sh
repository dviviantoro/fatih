#!/usr/bin/env bash
# Launcher for fatih-server. See `./start.sh --help` for modes.
#
# Three ways to run this project:
#   full       — web UI + REST/WebSocket API + the hands-free loop. For
#                development, or for talking to Fatih from a browser.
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
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

MODE="${1:-full}"

case "$MODE" in
    full | ui | web)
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
    -h | --help | help)
        cat <<'EOF'
Usage: ./start.sh [mode]

Modes:
  full       (default) Web UI + REST/WebSocket API + hands-free loop.
             Use this for development, or to reach Fatih from a browser
             (chat/voice/phone-mic/hands-free-monitor/knowledge/config
             pages).

  headless   Hands-free loop only — no web server, no UI, no open ports.
             This is what the robot should run in production: wake word
             -> listen -> RAG/LLM -> TTS, driven entirely by the
             physical USB mic/speaker. Stop with Ctrl+C or SIGTERM.

  phone-mic  Web UI + REST/WebSocket API, same as 'full', but the
             physical USB mic/speaker hands-free loop is disabled. Use
             this when your phone (opening the /ptt page, on the same
             Wi-Fi network) is acting as a hold-to-talk portable mic, so
             it isn't competing with the robot's own mic for the same
             conversation.

Examples:
  ./start.sh              # full server, for browser access
  ./start.sh headless     # robot mode, no web server
  ./start.sh phone-mic    # web server, phone as mic, robot's own mic off

Environment:
  RUST_LOG   Log verbosity (default: info). E.g. RUST_LOG=debug,orchestrator=trace

For an always-on robot deployment, run this under a process supervisor
(systemd, e.g.) rather than backgrounding it by hand — that gets you
auto-restart-on-crash and auto-start-on-boot for free. A minimal unit:

  [Service]
  WorkingDirectory=/home/nvidia/Project/fatih
  ExecStart=/home/nvidia/Project/fatih/start.sh headless
  Restart=on-failure

  [Install]
  WantedBy=multi-user.target
EOF
        exit 0
        ;;
    *)
        echo "Unknown mode: '$MODE' (expected 'full', 'headless', or 'phone-mic' — see ./start.sh --help)" >&2
        exit 1
        ;;
esac

if pgrep -x fatih-server >/dev/null 2>&1; then
    echo "fatih-server is already running (pid $(pgrep -x fatih-server | tr '\n' ' '))." >&2
    echo "Stop it first: pkill -x fatih-server" >&2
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

echo "==================================================================="
echo " Fatih — offline voice assistant"
echo "==================================================================="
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
echo " Config file: ${CONFIG_FILE}${CONFIG_NOTE}"
echo " Log level:   ${RUST_LOG:-info} (override: RUST_LOG=debug ./start.sh $MODE)"
echo " Stop with:   Ctrl+C, or from another shell: pkill -x fatih-server"
echo "==================================================================="

if [ "$HEADLESS" = true ]; then
    exec cargo run --release --bin fatih-server -- --headless
elif [ "$PHONE_MIC" = true ]; then
    exec cargo run --release --bin fatih-server -- --phone-mic
else
    exec cargo run --release --bin fatih-server
fi
