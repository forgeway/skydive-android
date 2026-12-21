#!/bin/bash
# Start, stop or inspect the local TTS HTTP service (127.0.0.1:8793).
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

TTS_PORT="${TTS_PORT:-8793}"
if [ -x "$SKYDIVE_HOME/tts-venv/bin/python" ]; then
    TTS_PY="$SKYDIVE_HOME/tts-venv/bin/python"
elif [ -n "$OMLX_BIN" ] && [ -x "$(dirname "$OMLX_BIN")/python" ] && "$(dirname "$OMLX_BIN")/python" -c "import mlx_audio" 2>/dev/null; then
    TTS_PY="$(dirname "$OMLX_BIN")/python"
else
    TTS_PY="$SKYDIVE_PYTHON"
fi

pid_on_port() {
    lsof -nP -iTCP:"$TTS_PORT" -sTCP:LISTEN -t 2>/dev/null | head -1 || true
}

case "${1:-status}" in
    start)
        pid="$(pid_on_port)"
        if [ -n "$pid" ]; then
            echo "tts already listening on 127.0.0.1:$TTS_PORT (pid $pid)"
            exit 0
        fi
        mkdir -p "$SKYDIVE_HOME/logs"
        PYTHONPATH="$ROOT:${PYTHONPATH:-}" nohup "$TTS_PY" "$SVC_DIR/server.py" --port "$TTS_PORT" > "$SKYDIVE_HOME/logs/tts-$TTS_PORT.log" 2>&1 &
        for _ in $(seq 1 30); do
            if curl -sf -m 2 "http://127.0.0.1:$TTS_PORT/health" >/dev/null 2>&1; then
                curl -s -m 5 "http://127.0.0.1:$TTS_PORT/health"
                echo
                exit 0
            fi
            sleep 0.5
        done
        echo "tts server failed to start; see $SKYDIVE_HOME/logs/tts-$TTS_PORT.log" >&2
        exit 1
        ;;
    stop)
        pid="$(pid_on_port)"
        [ -z "$pid" ] && { echo "not running"; exit 0; }
        kill -TERM "$pid"
        for _ in $(seq 1 20); do [ -z "$(pid_on_port)" ] && break; sleep 0.3; done
        echo "stopped"
        ;;
    status)
        pid="$(pid_on_port)"
        [ -z "$pid" ] && { echo "not running on 127.0.0.1:$TTS_PORT"; exit 1; }
        curl -s -m 5 "http://127.0.0.1:$TTS_PORT/health"
        echo
        ;;
    *)
        echo "usage: $0 {start|stop|status}" >&2
        exit 2
        ;;
esac
