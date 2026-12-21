#!/bin/bash
# Start, stop or inspect the local Whisper ASR HTTP service (127.0.0.1:8792).
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

ASR_PORT="${ASR_PORT:-8792}"
ASR_VENV="$SKYDIVE_HOME/asr-venv"
if [ -x "$ASR_VENV/bin/python" ]; then
    ASR_PY="$ASR_VENV/bin/python"
else
    ASR_PY="$SKYDIVE_PYTHON"
fi

pid_on_port() {
    lsof -nP -iTCP:"$ASR_PORT" -sTCP:LISTEN -t 2>/dev/null | head -1 || true
}

case "${1:-status}" in
    start)
        pid="$(pid_on_port)"
        if [ -n "$pid" ]; then
            echo "asr already listening on 127.0.0.1:$ASR_PORT (pid $pid)"
            exit 0
        fi
        mkdir -p "$SKYDIVE_HOME/logs"
        nohup "$ASR_PY" "$SVC_DIR/server.py" --port "$ASR_PORT" > "$SKYDIVE_HOME/logs/asr-$ASR_PORT.log" 2>&1 &
        for _ in $(seq 1 30); do
            if curl -sf -m 2 "http://127.0.0.1:$ASR_PORT/health" >/dev/null 2>&1; then
                curl -s -m 5 "http://127.0.0.1:$ASR_PORT/health"
                echo
                exit 0
            fi
            sleep 0.5
        done
        echo "asr server failed to start; see $SKYDIVE_HOME/logs/asr-$ASR_PORT.log" >&2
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
        [ -z "$pid" ] && { echo "not running on 127.0.0.1:$ASR_PORT"; exit 1; }
        curl -s -m 5 "http://127.0.0.1:$ASR_PORT/health"
        echo
        ;;
    *)
        echo "usage: $0 {start|stop|status}" >&2
        exit 2
        ;;
esac
