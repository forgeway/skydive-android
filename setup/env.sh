#!/bin/bash
# Portable environment discovery and pinned versions for setup.sh and services/*.
SKYDIVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SKYDIVE_HOME="${SKYDIVE_HOME:-$HOME/.local/share/skydive-android}"
export VP_PORT="${VP_PORT:-8791}"

_conda_base=""
if command -v conda >/dev/null 2>&1; then
    _conda_base="$(conda info --base 2>/dev/null || true)"
else
    for _d in "$HOME"/miniforge3 "$HOME"/miniconda3 "$HOME"/*conda* /opt/homebrew/Caskroom/*/base /opt/homebrew/*conda*; do
        [ -d "$_d/envs" ] && { _conda_base="$_d"; break; }
    done
fi

# Resolve pilot Python: local .venv -> active $VIRTUAL_ENV -> conda env with mlx_whisper -> python3
if [ -z "${SKYDIVE_PYTHON:-}" ]; then
    if [ -x "$SKYDIVE_ROOT/.venv/bin/python" ]; then
        export SKYDIVE_PYTHON="$SKYDIVE_ROOT/.venv/bin/python"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        export SKYDIVE_PYTHON="$VIRTUAL_ENV/bin/python"
    elif [ -n "$_conda_base" ] && [ -x "$_conda_base/envs/ai/bin/python" ]; then
        export SKYDIVE_PYTHON="$_conda_base/envs/ai/bin/python"
    else
        export SKYDIVE_PYTHON="$(command -v python3 || true)"
    fi
fi

# Resolve oMLX binary: $SKYDIVE_HOME/omlx-venv -> PATH -> conda env with omlx
if [ -z "${OMLX_BIN:-}" ]; then
    if [ -x "$SKYDIVE_HOME/omlx-venv/bin/omlx" ]; then
        export OMLX_BIN="$SKYDIVE_HOME/omlx-venv/bin/omlx"
    elif command -v omlx >/dev/null 2>&1; then
        export OMLX_BIN="$(command -v omlx)"
    elif [ -n "$_conda_base" ] && [ -x "$_conda_base/envs/omlx/bin/omlx" ]; then
        export OMLX_BIN="$_conda_base/envs/omlx/bin/omlx"
    else
        export OMLX_BIN=""
    fi
fi

# Resolve Android SDK root
if [ -z "${ANDROID_SDK_ROOT:-}" ]; then
    if [ -n "${ANDROID_HOME:-}" ] && [ -d "$ANDROID_HOME" ]; then
        export ANDROID_SDK_ROOT="$ANDROID_HOME"
    elif [ -d "$HOME/Library/Android/sdk" ]; then
        export ANDROID_SDK_ROOT="$HOME/Library/Android/sdk"
    elif [ -d "$HOME/Android/Sdk" ]; then
        export ANDROID_SDK_ROOT="$HOME/Android/Sdk"
    else
        export ANDROID_SDK_ROOT="$SKYDIVE_HOME/android-sdk"
    fi
fi
export ANDROID_HOME="$ANDROID_SDK_ROOT"
export PATH="$ANDROID_SDK_ROOT/platform-tools:$ANDROID_SDK_ROOT/emulator:$ANDROID_SDK_ROOT/cmdline-tools/latest/bin:$PATH"

# Pinned oMLX v0.8.5 & companion git commits (vetted for Qwen4 + hot prefix cache + xgrammar)
export OMLX_SRC="${OMLX_SRC:-$SKYDIVE_HOME/src/omlx}"
export OMLX_DEPS="${OMLX_DEPS:-$SKYDIVE_HOME/src/omlx-deps}"
export OMLX_TAG="v0.8.5"
export OMLX_COMMIT="318f6c6"
export PIN_MLX_LM="https://github.com/ml-explore/mlx-lm 0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d"
export PIN_MLX_EMBEDDINGS="https://github.com/Blaizzy/mlx-embeddings 32981fa4e8064ed664b52071789dd18271fe4206"
export PIN_MLX_VLM="https://github.com/Neywa-Labs/mlx-vlm 36494b42c7676081aa3c14878b3175b90c2fedf4"
export PIN_MLX_AUDIO="https://github.com/Neywa-Labs/mlx-audio 1157775c1999654b1ebde41ed03d88108e23f88b"
export PIN_XGRAMMAR="0.2.9"
export ANDROID_CMDLINE_ZIP_URL="https://dl.google.com/android/repository/commandlinetools-mac-11076708_latest.zip"
export SKYDIVE_AVD_NAME="${SKYDIVE_AVD_NAME:-skydive_api35}"
