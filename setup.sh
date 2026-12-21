#!/bin/bash
# One-click setup & doctor check for skydive-android.
#
# Installs the minimal agent client (`numpy` + `Pillow`) and sets up each service in `services/{vlm,asr,tts,android}`
# whose mode is `"local"` in `config.json` (services set to `"remote"` need no local weights or servers).
#
# Usage:
#   ./setup.sh                      # Setup client + all "local" services in config.json
#   ./setup.sh --lite               # Lightweight models (2.9 GB Qwen3.5-4B + macOS say TTS)
#   ./setup.sh --only vlm,asr       # Setup only selected local services
#   ./setup.sh --client-only        # Setup only the API client (when all services are remote)
#   ./setup.sh --with-video         # Also install ffmpeg + playwright for 1080p video/GIF generation
#   ./setup.sh --check              # Non-destructive health check
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/setup/env.sh"

MODE="install"
LITE=0
SKIP_MODELS=0
CLIENT_ONLY=0
WITH_VIDEO=0
ONLY=""

while [ $# -gt 0 ]; do
    case "$1" in
        --check)        MODE="check" ;;
        --lite)         LITE=1 ;;
        --skip-models)  SKIP_MODELS=1 ;;
        --client-only)  CLIENT_ONLY=1 ;;
        --with-video)   WITH_VIDEO=1 ;;
        --only)         shift; ONLY="${1:-}" ;;
        --only=*)       ONLY="${1#*=}" ;;
        -h|--help)
            sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "unknown option: $1 (run $0 --help)" >&2
            exit 2
            ;;
    esac
    shift
done

[ -f "$HERE/config.json" ] || cp "$HERE/config.example.json" "$HERE/config.json"

client_deps_ok() {
    local py="${1:-}"
    [ -n "$py" ] && [ -x "$py" ] || return 1
    "$py" -c "import numpy, PIL, soundfile, pytest, pyflakes" >/dev/null 2>&1
}

want_service() {
    local svc="$1"
    [ "$CLIENT_ONLY" -eq 1 ] && return 1
    if [ -n "$ONLY" ]; then
        echo ",$ONLY," | grep -q ",$svc,"
        return $?
    fi
    "$SKYDIVE_PYTHON" - "$HERE/config.json" "$svc" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
mode = (cfg.get(sys.argv[2]) or {}).get("mode", "local")
raise SystemExit(0 if mode == "local" else 1)
PY
}

doctor() {
    local rc=0
    echo "== skydive-android doctor =="
    echo "  host                         : $(uname -s) $(uname -m)"
    echo "  config                       : $HERE/config.json"
    if client_deps_ok "$SKYDIVE_PYTHON"; then
        echo "  agent client python          : OK ($SKYDIVE_PYTHON)"
    else
        echo "  agent client python          : MISSING ($SKYDIVE_PYTHON)"
        return 1
    fi
    local lite_opt=""
    [ "$LITE" -eq 1 ] && lite_opt="--lite"
    for svc in vlm asr tts android; do
        if want_service "$svc"; then
            bash "$HERE/services/$svc/setup.sh" --check $lite_opt || rc=1
        else
            url="$("$SKYDIVE_PYTHON" -c "import json; c=json.load(open('$HERE/config.json')).get('$svc',{}); print(c.get('base_url') or c.get('adb_server_socket') or 'remote')")"
            echo "  $svc service                 : REMOTE ($url)"
        fi
    done
    return "$rc"
}

if [ "$MODE" = "check" ]; then
    doctor
    exit $?
fi

# 1. Core API client environment (only numpy + Pillow + optional macOS Vision!)
echo "== [1/3] Setting up skydive-android API client =="
if client_deps_ok "$SKYDIVE_PYTHON"; then
    echo "[client] Reusing ready Python environment: $SKYDIVE_PYTHON"
else
    PY311=""
    for cand in python3.12 python3.11 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 python3; do
        p="$(command -v "$cand" 2>/dev/null || true)"
        if [ -n "$p" ] && "$p" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            PY311="$p"
            break
        fi
    done
    if [ -z "$PY311" ]; then
        if command -v brew >/dev/null 2>&1; then
            brew install python@3.11
            PY311="$(brew --prefix python@3.11)/bin/python3.11"
        else
            echo "ERROR: Python >= 3.11 is required." >&2
            exit 1
        fi
    fi
    "$PY311" -m venv "$HERE/.venv"
    export SKYDIVE_PYTHON="$HERE/.venv/bin/python"
    "$SKYDIVE_PYTHON" -m pip install --upgrade pip --timeout 120 --retries 5
    "$SKYDIVE_PYTHON" -m pip install -r "$HERE/requirements.txt" --timeout 120 --retries 8
fi

if [ "$WITH_VIDEO" -eq 1 ]; then
    if ! command -v ffmpeg >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
        brew install ffmpeg
    fi
    "$SKYDIVE_PYTHON" -c "import playwright" 2>/dev/null || "$SKYDIVE_PYTHON" -m pip install "playwright==1.50.0" --timeout 120 --retries 5
fi

# 2. Local services requested by config.json / --only
echo "== [2/3] Setting up local services =="
svc_flags=""
[ "$LITE" -eq 1 ] && svc_flags="$svc_flags --lite"
[ "$SKIP_MODELS" -eq 1 ] && svc_flags="$svc_flags --skip-models"

for svc in vlm asr tts android; do
    if want_service "$svc"; then
        echo "--- services/$svc ---"
        bash "$HERE/services/$svc/setup.sh" $svc_flags
    else
        echo "--- services/$svc: skipped (configured as remote) ---"
    fi
done

# 3. Verify tests & doctor
echo "== [3/3] Running test suite & health check =="
if [ -d "$HERE/tests" ]; then
    "$SKYDIVE_PYTHON" -m pytest "$HERE/tests" -q
fi
doctor

cat <<EOF

Setup complete!
  1. Edit config.json to switch any service between "local" and "remote" API mode.
  2. Start all configured local services:   ./services.sh start
  3. Run a spoken command on Android:       ./run pilot.cli voice "打开设置，把深色模式打开" --home
  4. Stop all local services when done:     ./services.sh stop
EOF
