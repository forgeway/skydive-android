#!/bin/bash
# Start, stop, reset or inspect standard Android device/AVD(s).
set -euo pipefail

SVC_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SVC_DIR/../.." && pwd)"
source "$ROOT/setup/env.sh"

mkdir -p "$SKYDIVE_HOME/logs"

configured_avd() {
    if [ -n "${SKYDIVE_AVD:-}" ]; then
        echo "$SKYDIVE_AVD"
        return
    fi
    if [ -f "$ROOT/config.json" ] && [ -x "$SKYDIVE_PYTHON" ]; then
        "$SKYDIVE_PYTHON" -c "import json; print(json.load(open('$ROOT/config.json')).get('android',{}).get('avd',''))" 2>/dev/null || true
    fi
}

pick_avd() {
    local want
    want="$(configured_avd)"
    if [ -n "$want" ]; then
        echo "$want"
        return
    fi
    if [ -x "$ANDROID_SDK_ROOT/emulator/emulator" ]; then
        "$ANDROID_SDK_ROOT/emulator/emulator" -list-avds 2>/dev/null | grep -v '^$' | head -1 || true
    fi
}

cmd="${1:-status}"
shift || true

ADB="$(command -v adb || echo "$ANDROID_SDK_ROOT/platform-tools/adb")"
EMU="$ANDROID_SDK_ROOT/emulator/emulator"

case "$cmd" in
    start|up)
        count=1
        window_flag="-no-window"
        while [ $# -gt 0 ]; do
            case "$1" in
                -n)       shift; count="${1:-1}" ;;
                --window) window_flag="" ;;
            esac
            shift || true
        done

        online="$("$ADB" devices 2>/dev/null | awk 'NR>1 && $2=="device"{print $1}' | head -1 || true)"
        if [ "$count" -eq 1 ] && [ -n "$online" ]; then
            echo "reusing online device: $online"
            exit 0
        fi

        avd="$(pick_avd)"
        if [ -z "$avd" ]; then
            echo "No AVD found; run ./services/android/setup.sh or create an AVD in Android Studio." >&2
            exit 1
        fi
        for idx in $(seq 1 "$count"); do
            port=$((5552 + idx * 2))
            serial="emulator-$port"
            if "$ADB" devices | awk 'NR>1 && $2=="device"{print $1}' | grep -qx "$serial"; then
                echo "$serial already running"
                continue
            fi
            ro_flag=""
            [ "$count" -gt 1 ] && ro_flag="-read-only"
            nohup "$EMU" -avd "$avd" -port "$port" $window_flag -no-audio -no-boot-anim -gpu auto $ro_flag \
                > "$SKYDIVE_HOME/logs/$serial.log" 2>&1 &
            "$ADB" -s "$serial" wait-for-device
            for _ in $(seq 1 90); do
                [ "$("$ADB" -s "$serial" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] && break
                sleep 1
            done
            echo "$serial ($avd) ready"
        done
        ;;
    stop|down)
        for s in $("$ADB" devices 2>/dev/null | awk 'NR>1 && $1 ~ /^emulator-/ {print $1}'); do
            "$ADB" -s "$s" emu kill >/dev/null 2>&1 || true
        done
        echo "stopped emulators"
        ;;
    reset)
        serial="${1:-$("$ADB" devices 2>/dev/null | awk 'NR>1 && $2=="device"{print $1}' | head -1)}"
        "$ADB" -s "$serial" emu avd snapshot load skydive_clean >/dev/null 2>&1 || \
            "$ADB" -s "$serial" shell "cmd uimode night no; settings put global airplane_mode_on 0; input keyevent 3"
        echo "reset $serial"
        ;;
    status)
        "$ADB" devices -l
        ;;
    *)
        echo "usage: $0 {start|up [-n 1|2] [--window]|stop|down|reset [serial]|status}" >&2
        exit 2
        ;;
esac
