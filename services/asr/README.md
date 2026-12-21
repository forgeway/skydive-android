# ASR Service (`services/asr`)

Provides OpenAI-compatible speech-to-text (`POST /v1/audio/transcriptions`) for `skydive-android`.

## Local Setup & Run

```bash
./services/asr/setup.sh          # creates isolated venv + downloads whisper-small-mlx & whisper-large-v3-turbo
./services/asr/serve.sh start    # listens on http://127.0.0.1:8792
./services/asr/serve.sh status
./services/asr/serve.sh stop
```

## Using a Remote ASR API Instead

Edit `config.json` (no local Whisper weights or MLX needed):

```json
{
  "asr": {
    "mode": "remote",
    "base_url": "https://api.openai.com/v1",
    "api_key": "sk-...",
    "partial_model": "whisper-1",
    "final_model": "whisper-1"
  }
}
```
