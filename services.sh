#!/bin/bash
# Start, stop or inspect all services marked `"mode": "local"` in `config.json` (or selected via `--only vlm,asr,...`).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/setup/env.sh"

[ -f "$HERE/config.json" ] || cp "$HERE/config.example.json" "$HERE/config.json"

ACTION="${1:-status}"
shift || true
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --only)   shift; ONLY="${1:-}" ;;
        --only=*) ONLY="${1#*=}" ;;
    esac
    shift || true
done

svc_mode() {
    "$SKYDIVE_PYTHON" - "$HERE/config.json" "$1" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1])).get(sys.argv[2], {})
print(cfg.get("mode", "local"))
PY
}

svc_endpoint() {
    "$SKYDIVE_PYTHON" - "$HERE/config.json" "$1" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1])).get(sys.argv[2], {})
print(cfg.get("base_url") or cfg.get("adb_server_socket") or "adb")
PY
}

selected() {
    [ -z "$ONLY" ] && return 0
    echo ",$ONLY," | grep -q ",$1,"
}

case "$ACTION" in
    start|stop|status)
        rc=0
        for svc in android vlm asr tts; do
            selected "$svc" || continue
            mode="$(svc_mode "$svc")"
            if [ "$mode" = "local" ]; then
                printf "[%-7s · local ] " "$svc"
                bash "$HERE/services/$svc/serve.sh" "$ACTION" || rc=1
            else
                printf "[%-7s · remote] %s\n" "$svc" "$(svc_endpoint "$svc")"
            fi
        done
        exit "$rc"
        ;;
    *)
        echo "usage: $0 {start|stop|status} [--only android,vlm,asr,tts]" >&2
        exit 2
        ;;
esac
