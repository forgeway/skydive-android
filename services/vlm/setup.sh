#!/bin/bash
# Setup isolated local oMLX v0.8.5 VLM server + download Qwen4-35B / Qwen3.5-4B weights.
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

LITE=0
SKIP_MODELS=0
MODE="install"
for arg in "$@"; do
    case "$arg" in
        --check)       MODE="check" ;;
        --lite)        LITE=1 ;;
        --skip-models) SKIP_MODELS=1 ;;
    esac
done

omlx_ok() {
    [ -n "$OMLX_BIN" ] && [ -x "$OMLX_BIN" ] || return 1
    "$(dirname "$OMLX_BIN")/python" -c "import omlx, mlx, mlx_lm, mlx_vlm, xgrammar" >/dev/null 2>&1
}

if [ "$MODE" = "check" ]; then
    rc=0
    if omlx_ok; then
        echo "  vlm oMLX engine              : OK ($OMLX_BIN)"
    else
        echo "  vlm oMLX engine              : MISSING"
        rc=1
    fi
    lite_opt=""; [ "$LITE" -eq 1 ] && lite_opt="--lite"
    "$SKYDIVE_PYTHON" "$SVC_DIR/configure.py" --home "$SKYDIVE_HOME" $lite_opt --check || rc=1
    exit "$rc"
fi

if omlx_ok; then
    echo "[vlm] Reusing ready oMLX engine: $OMLX_BIN"
else
    OMLX_VENV="$SKYDIVE_HOME/omlx-venv"
    PY312=""
    for cand in python3.12 /opt/homebrew/bin/python3.12 python3; do
        p="$(command -v "$cand" 2>/dev/null || true)"
        if [ -n "$p" ] && "$p" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info < (3, 13) else 1)' 2>/dev/null; then
            PY312="$p"
            break
        fi
    done
    if [ -z "$PY312" ] && command -v brew >/dev/null 2>&1; then
        brew install python@3.12
        PY312="$(brew --prefix python@3.12)/bin/python3.12"
    fi
    mkdir -p "$SKYDIVE_HOME/src"
    [ -x "$OMLX_VENV/bin/python" ] || "$PY312" -m venv "$OMLX_VENV"
    OMLX_PY="$OMLX_VENV/bin/python"
    "$OMLX_PY" -m pip install --upgrade pip setuptools wheel "modelscope==1.23.0" --timeout 120 --retries 5

    if [ ! -d "$OMLX_SRC/.git" ]; then
        mkdir -p "$(dirname "$OMLX_SRC")"
        for i in 1 2 3 4 5; do
            git clone -q --depth 1 --branch "$OMLX_TAG" https://github.com/jundot/omlx.git "$OMLX_SRC" && break
            rm -rf "$OMLX_SRC"; echo "[vlm] retry oMLX clone ($i)..."; sleep 5
        done
    fi

    fetch_dep() {
        local dir="$OMLX_DEPS/$1" url="${2% *}" sha="${2#* }"
        [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$sha" ] && return 0
        rm -rf "$dir"; mkdir -p "$dir"; git -C "$dir" init -q && git -C "$dir" remote add origin "$url"
        for i in 1 2 3 4 5; do
            git -C "$dir" -c http.version=HTTP/1.1 fetch -q --depth 1 origin "$sha" && git -C "$dir" checkout -q FETCH_HEAD && return 0
            echo "[vlm] retry $1 ($i)..."; sleep 5
        done
        return 1
    }
    mkdir -p "$OMLX_DEPS"
    fetch_dep mlx-lm "$PIN_MLX_LM"
    fetch_dep mlx-embeddings "$PIN_MLX_EMBEDDINGS"
    fetch_dep mlx-vlm "$PIN_MLX_VLM"
    fetch_dep mlx-audio "$PIN_MLX_AUDIO"

    "$OMLX_PY" - "$OMLX_SRC/pyproject.toml" > "$OMLX_DEPS/plain-deps.txt" <<'PY'
import sys, tomllib
for dep in tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]:
    if "git+" not in dep:
        print(dep)
PY
    PIP="$OMLX_PY -m pip install --timeout 120 --retries 8"
    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.3.dev0
    $PIP -r "$OMLX_DEPS/plain-deps.txt"
    for d in mlx-lm mlx-embeddings mlx-vlm mlx-audio; do $PIP "$OMLX_DEPS/$d"; done
    $PIP --no-deps -e "$OMLX_SRC"
    $PIP "xgrammar==$PIN_XGRAMMAR"
    export OMLX_BIN="$OMLX_VENV/bin/omlx"
fi

# Use oMLX's Python (which has modelscope + huggingface_hub) to download/link VLM weights
DL_PY="$(dirname "$OMLX_BIN")/python"
[ -x "$DL_PY" ] || DL_PY="$SKYDIVE_PYTHON"
if [ "$SKIP_MODELS" -eq 1 ]; then
    "$DL_PY" "$SVC_DIR/configure.py" --home "$SKYDIVE_HOME" --link-only
else
    lite_opt=""; [ "$LITE" -eq 1 ] && lite_opt="--lite"
    "$DL_PY" "$SVC_DIR/configure.py" --home "$SKYDIVE_HOME" $lite_opt
fi
echo "[vlm] Setup complete."
