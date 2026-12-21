# Android Service (`services/android`)

Connects `skydive-android` to **any standard Android Studio AVD or physical ADB phone**. Low-memory customization is not required—any normal AVD (e.g. `1080x2400` Pixel) works out of the box (`pilot/device.py` automatically scales high-DPI screenshots for fast VLM inference while mapping taps back to exact physical screen pixels).

## Resolution Order

1. **Already-running ADB device / emulator**: reused immediately with zero downloads or reboot.
2. **Existing Android Studio AVD** (`emulator -list-avds` or `"avd"` in `config.json`): reused directly with normal RAM & hardware GPU (`-gpu auto`).
3. **Fresh machine with no AVD**: `./services/android/setup.sh` downloads official Google `cmdline-tools`, `platform-tools`, `emulator`, and creates a standard Pixel AVD (`skydive_api35`).

## Commands

```bash
./services/android/setup.sh                   # reuse existing device/AVD, or create a standard AVD if none exists
./services/android/serve.sh start             # pass `--window` to watch the emulator UI, or `-n 2` for dual-screen
./services/android/serve.sh status
./services/android/serve.sh stop
```
