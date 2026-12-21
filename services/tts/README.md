# TTS Service (`services/tts`)

Provides OpenAI-compatible text-to-speech (`POST /v1/audio/speech` and `/speak`) using `Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit` on Apple Silicon (`mlx-audio`, idle memory unload after 300 s) or macOS `say` (`--lite`).

## Local Setup & Run

```bash
./services/tts/setup.sh          # installs mlx-audio (or reuses oMLX venv) + downloads Qwen3-TTS weights
./services/tts/serve.sh start    # listens on http://127.0.0.1:8793
./services/tts/serve.sh status
./services/tts/serve.sh stop
```

## Using a Remote TTS Server Instead

Edit `config.json` (e.g. OpenAI TTS or any compatible `/v1/audio/speech` server):

```json
{
  "tts": {
    "mode": "remote",
    "base_url": "https://api.openai.com/v1",
    "api_key": "sk-...",
    "model": "tts-1",
    "voice": "nova"
  }
}
```
