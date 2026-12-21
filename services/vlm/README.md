# VLM Service (`services/vlm`)

Provides OpenAI-compatible multimodal chat completions (`POST /v1/chat/completions`) with **RAM-only hot KV prefix caching** (`hot_cache_only: true`, `6GB`) and **`xgrammar` EBNF structured decoding** via `oMLX v0.8.5`.

## Local Setup & Run

```bash
./services/vlm/setup.sh          # full Qwen4-35B-A3B-oQ4e-mtp + Qwen3.5-4B-4bit (pass --lite for 4B only)
./services/vlm/serve.sh start    # listens on http://127.0.0.1:8791
./services/vlm/serve.sh status
./services/vlm/serve.sh stop
```

## Using a Remote VLM API Instead

Edit `config.json` (set `"grammar": false` if the remote provider does not accept vLLM/oMLX `structured_outputs.grammar`):

```json
{
  "vlm": {
    "mode": "remote",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key": "sk-...",
    "model": "qwen-vl-max",
    "grammar": false
  }
}
```
