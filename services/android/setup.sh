#!/bin/bash
# Setup standard Android device/AVD environment:
# 1) Reuses any already-connected ADB device/emulator or existing Android Studio AVD if present.
# 2) Only downloads official Android SDK + creates a standard Pixel AVD if none exists on the machine.
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

online_devices() {
    command -v adb >/dev/null 2>&1 || return 0
    adb devices 2>/dev/null | awk 'NR>1 && $2=="device"{print $1}'
}

existing_avds() {
    [ -x "$ANDROID_SDK_ROOT/emulator/emulator" ] || return 0
    "$ANDROID_SDK_ROOT/emulator/emulator" -list-avds 2>/dev/null | grep -v '^$' || true
}

check_android() {
    local adb_bin online avds
    adb_bin="$(command -v adb || true)"
    if [ -z "$adb_bin" ]; then
        echo "  android adb                  : MISSING"
        return 1
    fi
    echo "  android adb                  : $adb_bin"
    online="$(online_devices | tr '\n' ' ')"
    if [ -n "$online" ]; then
        echo "  android active device(s)     : $online"
        return 0
    fi
    avds="$(existing_avds | tr '\n' ' ')"
    if [ -n "$avds" ]; then
        echo "  android emulator             : AVD(s) ready ($avds)"
        return 0
    fi
    echo "  android emulator             : MISSING (no connected device or AVD)"
    return 1
}

if [ "${1:-}" = "--check" ]; then
    check_android
    exit $?
fi

if [ -n "$(online_devices)" ]; then
    echo "[android] Found connected Android device/emulator ($(online_devices | tr '\n' ' ')); reusing directly."
    check_android
    exit 0
fi

if [ -n "$(existing_avds)" ]; then
    echo "[android] Found existing AVD(s): $(existing_avds | tr '\n' ' ') — reusing without extra downloads."
    check_android
    exit 0
fi

[ -d "/opt/homebrew/opt/openjdk@17/bin" ] && export PATH="/opt/homebrew/opt/openjdk@17/bin:$PATH"
if ! java -version >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
        echo "[android] Installing openjdk@17 via Homebrew for Android sdkmanager..."
        brew install openjdk@17
        export PATH="$(brew --prefix openjdk@17)/bin:$PATH"
    else
        echo "[android] ERROR: Java 17+ is required for Android sdkmanager (install Android Studio, Homebrew, or JDK 17)." >&2
        exit 1
    fi
fi

mkdir -p "$ANDROID_SDK_ROOT/cmdline-tools"
if [ ! -x "$ANDROID_SDK_ROOT/cmdline-tools/latest/bin/sdkmanager" ]; then
    echo "[android] Downloading official Google Android command-line tools..."
    tmp_zip="$(mktemp /tmp/cmdline-tools-XXXXXX.zip)"
    tmp_extract="$(mktemp -d /tmp/cmdline-extract-XXXXXX)"
    curl -fL --retry 5 --retry-delay 3 "$ANDROID_CMDLINE_ZIP_URL" -o "$tmp_zip"
    unzip -q "$tmp_zip" -d "$tmp_extract"
    rm -rf "$ANDROID_SDK_ROOT/cmdline-tools/latest"
    mv "$tmp_extract/cmdline-tools" "$ANDROID_SDK_ROOT/cmdline-tools/latest"
    rm -rf "$tmp_zip" "$tmp_extract"
fi

ARCH_ABI="arm64-v8a"
[ "$(uname -m)" = "x86_64" ] && ARCH_ABI="x86_64"
SYSIMG="system-images;android-35;google_apis;$ARCH_ABI"

SDKM="$ANDROID_SDK_ROOT/cmdline-tools/latest/bin/sdkmanager --sdk_root=$ANDROID_SDK_ROOT"
AVDM="$ANDROID_SDK_ROOT/cmdline-tools/latest/bin/avdmanager"

echo "[android] Installing platform-tools, emulator, and $SYSIMG..."
yes | $SDKM --licenses >/dev/null 2>&1 || true
$SDKM "platform-tools" "emulator" "$SYSIMG"

echo "[android] Creating standard AVD '$SKYDIVE_AVD_NAME'..."
echo "no" | "$AVDM" create avd -f -n "$SKYDIVE_AVD_NAME" -k "$SYSIMG" -d "pixel_6" || \
    echo "no" | "$AVDM" create avd -f -n "$SKYDIVE_AVD_NAME" -k "$SYSIMG"

check_android
