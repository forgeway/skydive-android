#!/bin/bash
# Setup isolated local Whisper ASR service (OpenAI-compatible /v1/audio/transcriptions on :8792).
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

ASR_VENV="$SKYDIVE_HOME/asr-venv"

resolve_asr_py() {
    if [ -x "$ASR_VENV/bin/python" ]; then
        echo "$ASR_VENV/bin/python"
    elif [ -n "$SKYDIVE_PYTHON" ] && [ -x "$SKYDIVE_PYTHON" ] && "$SKYDIVE_PYTHON" -c "import mlx_whisper, soundfile" 2>/dev/null; then
        echo "$SKYDIVE_PYTHON"
    else
        echo ""
    fi
}

if [ "${1:-}" = "--check" ]; then
    py="$(resolve_asr_py)"
    if [ -z "$py" ]; then
        echo "  asr service env              : MISSING"
        exit 1
    fi
    "$py" - "$ROOT" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from pilot.hub import find_cached
s = find_cached("mlx-community/whisper-small-mlx")
l = find_cached("mlx-community/whisper-large-v3-turbo")
print(f"  asr service env              : OK ({sys.executable})")
print(f"  asr whisper-small-mlx        : {s or 'MISSING'}")
print(f"  asr whisper-large-v3-turbo   : {l or 'MISSING'}")
raise SystemExit(0 if (s and l) else 1)
PY
    exit $?
fi

py="$(resolve_asr_py)"
if [ -z "$py" ]; then
    PY311="$(command -v python3.12 || command -v python3.11 || command -v python3)"
    echo "[asr] Creating isolated venv at $ASR_VENV..."
    mkdir -p "$SKYDIVE_HOME"
    "$PY311" -m venv "$ASR_VENV"
    "$ASR_VENV/bin/python" -m pip install --upgrade pip --timeout 120 --retries 5
    "$ASR_VENV/bin/python" -m pip install -r "$SVC_DIR/requirements.txt" --timeout 120 --retries 8
    py="$ASR_VENV/bin/python"
fi

if [ "${1:-}" != "--skip-models" ]; then
    echo "[asr] Ensuring Whisper models (ModelScope first, HuggingFace fallback)..."
    "$py" - "$ROOT" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from pilot.hub import resolve_model
for repo in ("mlx-community/whisper-small-mlx", "mlx-community/whisper-large-v3-turbo"):
    print("  ->", repo, ":", resolve_model(repo))
PY
fi
echo "[asr] Setup complete."
