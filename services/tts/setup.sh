#!/bin/bash
# Setup local Qwen3-TTS service (:8793). Reuses the oMLX Python env (which includes mlx-audio) or installs mlx-audio.
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

TTS_MODEL_REPO="${TTS_MODEL:-mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit}"

resolve_tts_py() {
    if [ -x "$SKYDIVE_HOME/tts-venv/bin/python" ]; then
        echo "$SKYDIVE_HOME/tts-venv/bin/python"
    elif [ -n "$OMLX_BIN" ] && [ -x "$(dirname "$OMLX_BIN")/python" ] && "$(dirname "$OMLX_BIN")/python" -c "import mlx_audio, soundfile" 2>/dev/null; then
        echo "$(dirname "$OMLX_BIN")/python"
    elif [ -n "$SKYDIVE_PYTHON" ] && [ -x "$SKYDIVE_PYTHON" ] && "$SKYDIVE_PYTHON" -c "import mlx_audio, soundfile" 2>/dev/null; then
        echo "$SKYDIVE_PYTHON"
    else
        echo ""
    fi
}

if [ "${1:-}" = "--check" ]; then
    py="$(resolve_tts_py)"
    if [ -n "$py" ]; then
        echo "  tts service env              : OK ($py, mlx-audio)"
    elif command -v say >/dev/null 2>&1; then
        echo "  tts service env              : OK (macOS say fallback; run ./services/tts/setup.sh for neural Qwen3-TTS)"
        exit 0
    else
        echo "  tts service env              : MISSING"
        exit 1
    fi
    "$SKYDIVE_PYTHON" - "$ROOT" "$TTS_MODEL_REPO" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from pilot.hub import find_cached
found = find_cached(sys.argv[2])
print(f"  tts model                    : {found or 'MISSING (' + sys.argv[2] + ')'}")
raise SystemExit(0 if found else 1)
PY
    exit $?
fi

if [ "${1:-}" = "--lite" ]; then
    echo "[tts] --lite selected: using zero-download macOS say HTTP backend on :8793."
    exit 0
fi

py="$(resolve_tts_py)"
if [ -z "$py" ]; then
    TTS_VENV="$SKYDIVE_HOME/tts-venv"
    PY312="$(command -v python3.12 || command -v python3.11 || command -v python3)"
    echo "[tts] Creating isolated venv at $TTS_VENV..."
    mkdir -p "$SKYDIVE_HOME/src"
    "$PY312" -m venv "$TTS_VENV"
    "$TTS_VENV/bin/python" -m pip install --upgrade pip setuptools wheel --timeout 120 --retries 5
    "$TTS_VENV/bin/python" -m pip install -r "$SVC_DIR/requirements.txt" --timeout 120 --retries 8
    # Install pinned mlx-audio commit
    url="${PIN_MLX_AUDIO% *}"; sha="${PIN_MLX_AUDIO#* }"
    dir="$SKYDIVE_HOME/src/mlx-audio"
    if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" != "$sha" ]; then
        rm -rf "$dir"; mkdir -p "$dir"; git -C "$dir" init -q && git -C "$dir" remote add origin "$url"
        git -C "$dir" -c http.version=HTTP/1.1 fetch -q --depth 1 origin "$sha" && git -C "$dir" checkout -q FETCH_HEAD
    fi
    "$TTS_VENV/bin/python" -m pip install "$dir" --timeout 120 --retries 8
    py="$TTS_VENV/bin/python"
fi

if [ "${1:-}" != "--skip-models" ]; then
    echo "[tts] Ensuring $TTS_MODEL_REPO (ModelScope first, HuggingFace fallback)..."
    "$SKYDIVE_PYTHON" - "$ROOT" "$TTS_MODEL_REPO" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from pilot.hub import resolve_model
print("  ->", resolve_model(sys.argv[2]))
PY
fi
echo "[tts] Setup complete."
