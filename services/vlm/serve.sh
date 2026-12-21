#!/bin/bash
# Start, stop or inspect the local oMLX VLM HTTP service (127.0.0.1:8791, RAM-only hot prefix cache).
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

server_pid() {
    lsof -nP -iTCP:"$VP_PORT" -sTCP:LISTEN -t 2>/dev/null | head -1 || true
}

case "${1:-status}" in
    start)
        if [ -z "$OMLX_BIN" ] || [ ! -x "$OMLX_BIN" ]; then
            echo "oMLX not installed; run ./services/vlm/setup.sh first" >&2
            exit 1
        fi
        pid="$(server_pid)"
        if [ -n "$pid" ]; then
            echo "vlm already listening on 127.0.0.1:$VP_PORT (pid $pid)"
            exit 0
        fi
        mkdir -p "$SKYDIVE_HOME/models" "$SKYDIVE_HOME/omlx" "$SKYDIVE_HOME/logs"
        "$SKYDIVE_PYTHON" "$SVC_DIR/configure.py" --home "$SKYDIVE_HOME" --link-only >/dev/null
        (
            for v in $(env | grep -E '^(LOONG_|ACP_|AGENT_BOSS_)' | cut -d= -f1); do unset "$v"; done
            nohup "$OMLX_BIN" serve \
                --model-dir "$SKYDIVE_HOME/models" \
                --base-path "$SKYDIVE_HOME/omlx" \
                --port "$VP_PORT" \
                --hot-cache-max-size 6GB \
                --paged-ssd-cache-max-size 1MB \
                --no-hf-cache \
                --headless > "$SKYDIVE_HOME/logs/omlx-$VP_PORT.log" 2>&1 &
        )
        for _ in $(seq 1 40); do
            if curl -sf -m 2 "http://127.0.0.1:$VP_PORT/health" >/dev/null 2>&1; then
                curl -s -m 5 "http://127.0.0.1:$VP_PORT/health"
                echo
                exit 0
            fi
            sleep 1
        done
        echo "vlm server failed to start; see $SKYDIVE_HOME/logs/omlx-$VP_PORT.log" >&2
        exit 1
        ;;
    stop)
        pid="$(server_pid)"
        [ -z "$pid" ] && { echo "not running"; exit 0; }
        kill -TERM "$pid"
        for _ in $(seq 1 20); do [ -z "$(server_pid)" ] && break; sleep 0.5; done
        echo "stopped"
        ;;
    status)
        pid="$(server_pid)"
        [ -z "$pid" ] && { echo "not running on 127.0.0.1:$VP_PORT"; exit 1; }
        curl -s -m 5 "http://127.0.0.1:$VP_PORT/health"
        echo
        ;;
    *)
        echo "usage: $0 {start|stop|status}" >&2
        exit 2
        ;;
esac
