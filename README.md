# skydive-android

An experimental Skydive-style voice + screen Personal Agent running on Apple Silicon (`M3 Max 64 GB`), driving one or two Android 15 emulators / devices via `Qwen4-35B-A3B` / `Qwen3.5-4B` (`oMLX` or remote OpenAI-compatible VLM API) and streaming Whisper (`mlx-whisper` / `/v1/audio/transcriptions`).

Built to test—with controlled ablations and real device state checks—the engineering claims from the Qwen4-35B-A3B Skydive reproduction video:

1. **Visual pre-caching** (idle frame pre-prefilled into KV + ViT cache before the user speaks)
2. **Pseudo-streaming ASR + early decision** ("act while the user is still speaking", `wait()` until intent is unambiguous)
3. **Grammar-constrained programmatic multi-action calls** + line-by-line early execution + runtime OCR (`tap_text`)
4. **Mid-task frame updates, single-frame history, loop guards, thinking mode, small-model comparison, and dual-screen control**

![skydive-android overview: live race, visual pre-cache, streaming pivot, and dual-Android control](docs/media/overview.gif)

## Architecture & Layout (Open-Source Libraries + Local/Remote Service APIs)

Core open-source acceleration libraries (`mlx`, `mlx-whisper`, `soundfile`, `Pillow`, `numpy`, `pyobjc-framework-Vision`) are installed automatically by `./setup.sh`, with **zero dependency on machine-specific private repositories or services**. Every capability (`vlm`, `asr`, `tts`, `android`) is configured in `config.json` (`config.example.json`) so you can run high-speed local services under `services/<name>/` (or `"mode": "inprocess"` Metal GPU for ASR) or point to any remote OpenAI-compatible API:

| Path | Role |
|---|---|
| `config.example.json` | Unified `"local"` / `"inprocess"` / `"remote"` configuration for `vlm`, `asr`, `tts`, and `android` |
| `setup.sh` | **One-click installer & doctor check** (`./setup.sh`, `--only vlm,asr`, `--client-only`, `--lite`, `--check`) |
| `services.sh` | Starts, stops, or checks every service marked `"mode": "local"` in `config.json` |
| `services/vlm/` | Local VLM service (`:8791`): `oMLX v0.8.5` + `Qwen4-35B-A3B` / `Qwen3.5-4B` + `6GB` RAM-only hot prefix cache |
| `services/asr/` | Local ASR service (`:8792`): OpenAI-compatible `POST /v1/audio/transcriptions` (`whisper-small-mlx` + `whisper-large-v3-turbo`) |
| `services/tts/` | Local TTS service (`:8793`): OpenAI-compatible `POST /v1/audio/speech` (`Qwen3-TTS-12Hz-1.7B` or macOS `say`) |
| `services/android/` | Local Android service: reuses any connected phone / existing Android Studio AVD, or creates a standard AVD if none exists |
| `requirements.txt` | High-performance open-source runtime dependencies (`numpy`, `Pillow`, `soundfile`, `mlx`, `mlx-whisper`, `pyobjc-framework-Vision`, `modelscope`) |
| `pilot/settings.py` | Loads `config.json` + `SKYDIVE_*` environment variable overrides |
| `pilot/model.py` | Streaming HTTP/HTTPS VLM client (`Bearer` auth, `precache()`, `on_line` callback) |
| `pilot/asr.py` | Streaming ASR (`mlx-whisper` in-process Metal GPU or persistent-HTTP `/v1/audio/transcriptions`, LocalAgreement-2 every 0.3 s) |
| `pilot/voice.py` | `soundfile` (`libsndfile`) audio I/O + TTS HTTP API client (with optional system `say` fallback) |
| `pilot/device.py` | Fast `adb` driver (local or remote `ADB_SERVER_SOCKET`, persistent `adb shell` ~8 ms per tap) |
| `pilot/ocr.py` | macOS `Vision.framework` OCR (~65 ms) with automatic stdlib `uiautomator` XML fallback |
| `pilot/actions.py` | EBNF action grammar (`xgrammar`) and parser (`tap`, `tap_text`, `swipe`, `scroll`, `type`, `key`, `open_app`, `open_app_on`, `focus`, `wait`, `done`, `note`) |
| `pilot/agent.py` | Unified voice + screen control loop (`Config` switches for every engineering technique) |
| `pilot/tasks.py` | 13 single-screen tasks (`simple`, `medium`, `complex`, `duplex`) with `adb` ground-truth state checks |
| `pilot/multiscreen.py` | `CompositeDevice` (`732x824` stitched dual-emulator workspace) + 3 dual-screen tasks |
| `docs/media/overview.gif` | Core overview GIF embedded at the top of this README |

## One-Click Setup & Quick Start

### Option A: Full Local Stack on Apple Silicon (reproduces our exact setup)

```bash
# 1. Setup client + all local services (pass --lite on 16-32 GB Macs for 2.9 GB Qwen3.5-4B)
./setup.sh
./setup.sh --check          # inspect client + all 4 services

# 2. Start all local services (Android emulator + VLM :8791 + ASR :8792 + TTS :8793)
./services.sh start

# 3. Run a spoken (streaming ASR) or typed instruction
./run pilot.cli voice "打开设置，把深色模式打开" --home
./run pilot.cli say   "打开设置，把深色模式打开" --home

# 4. Run unit tests & benchmarks, then stop local services
./run pytest tests -q
./services.sh stop
```

### Option B: Mix Local & Remote Cloud APIs (`config.json`)

Any service in `config.json` can be switched to `"mode": "remote"` (for example using a cloud VLM or OpenAI/Groq Whisper API while keeping a local Android emulator—`./setup.sh` will automatically skip downloading local weights for remote services):

```bash
cp config.example.json config.json
# Edit config.json: set vlm/asr/tts "mode": "remote", "base_url": "https://...", "api_key": "sk-..."
./setup.sh                  # installs only numpy + Pillow + whichever services remain "local"
./services.sh start
./run pilot.cli voice "打开设置，把深色模式打开" --home
```

## Results Overview

Measured on `M3 Max 64 GB` with `oMLX v0.8.5` and Android 15 (`360x800`):

- **Visual pre-caching**: Cuts VLM latency by roughly **50%** (`~590 ms -> ~280 ms` on `Qwen4-35B-A3B-mmap`, `~470 ms -> ~210 ms` on `Qwen3.5-4B-4bit`).
- **Streaming ASR + early decision**: Reduces median first action from `~4.7 s` to `~1.3 s`, acting roughly **2 s before** the user finishes speaking.
- **Task performance (13 tasks)**:
  - `Qwen4-35B-A3B-mmap` (`thinking=False`): passes most simple/medium/duplex tasks (`9/13` single pass, up to `11/13` across repeats) at `~0.5 s` per step.
  - `Qwen4-35B-A3B-mmap` (`thinking=True`): unlocks harder stateful widgets (e.g., TimePicker alarm) at roughly `1.5–2.6x` latency.
  - `Qwen3.5-4B-4bit`: faster prefill, but weaker on early intent detection and mid-sentence self-correction (`6/13`).
- **Dual-screen control**: Handles two emulators side by side for multi-app and settings commands, with cross-screen reading working when grounded accurately.
- **Key takeaways**: Grammar-constrained decoding (`xgrammar`) is critical for reliable non-thinking action output; keeping only the latest screenshot in context prevents coordinate drift.
