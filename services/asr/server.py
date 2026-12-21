"""Standalone local ASR HTTP service (`127.0.0.1:8792`) speaking OpenAI's `POST /v1/audio/transcriptions` contract.

Holds `whisper-small-mlx` (fast 0.3s streaming partials) and `whisper-large-v3-turbo` (accurate final utterances)
with one GPU lock and automatic idle memory unload.
"""
from __future__ import annotations

import argparse
import email
import gc
import http.server
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from mlx_whisper import audio as wa  # noqa: E402
from mlx_whisper.decoding import DecodingOptions, decode  # noqa: E402
from mlx_whisper.load_models import load_model  # noqa: E402
from pilot.hub import resolve_model  # noqa: E402

try:
    from Foundation import NSString
except ImportError:
    NSString = None

SAMPLE_RATE = 16000
IDLE_UNLOAD_SECONDS = float(os.environ.get("ASR_IDLE_UNLOAD_SECONDS", "600"))
ALIASES = {
    "whisper-small-mlx": "mlx-community/whisper-small-mlx",
    "whisper-large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "whisper-large-v3-turbo-q4": "mlx-community/whisper-large-v3-turbo-q4",
    "whisper-1": "mlx-community/whisper-large-v3-turbo",
}


def simplified(text: str) -> str:
    if NSString is None or text.isascii():
        return text
    return str(NSString.stringWithString_(text).stringByApplyingTransform_reverse_("Hant-Hans", False))


def decode_wav_16k(data: bytes) -> np.ndarray:
    arr, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != SAMPLE_RATE and len(arr):
        dst_len = max(1, round(len(arr) * SAMPLE_RATE / sr))
        arr = np.interp(np.linspace(0.0, 1.0, dst_len, endpoint=False),
                        np.linspace(0.0, 1.0, len(arr), endpoint=False), arr).astype(np.float32)
    return arr


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], bytes]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    msg = email.message_from_bytes(raw_msg)
    fields: dict[str, str] = {}
    file_bytes = b""
    for part in msg.walk():
        if part.is_multipart():
            continue
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if part.get_filename() or name == "file":
            file_bytes = payload
        elif name:
            fields[name] = payload.decode(errors="replace")
    return fields, file_bytes


class ASREngine:
    def __init__(self, idle_unload: float = IDLE_UNLOAD_SECONDS):
        self._models: dict = {}
        self._lock = threading.Lock()
        self._last_used: float | None = None
        self.idle_unload = idle_unload
        self.requests = 0

    def status(self) -> dict:
        idle = (time.monotonic() - self._last_used) if (self._last_used and self._models) else None
        return {
            "ok": True,
            "loaded_models": list(self._models.keys()),
            "idle_seconds": round(idle, 1) if idle is not None else None,
            "idle_unload_seconds": self.idle_unload,
            "requests": self.requests,
        }

    def maybe_unload(self) -> None:
        if not self._models or self.idle_unload <= 0 or self._last_used is None:
            return
        if time.monotonic() - self._last_used < self.idle_unload:
            return
        with self._lock:
            if self._models and self._last_used and time.monotonic() - self._last_used >= self.idle_unload:
                self._models.clear()
                gc.collect()
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

    def transcribe(self, wav_bytes: bytes, model_name: str, language: str | None) -> str:
        samples = decode_wav_16k(wav_bytes)
        repo = ALIASES.get(model_name, model_name)
        with self._lock:
            if model_name not in self._models:
                path = resolve_model(repo)
                self._models[model_name] = load_model(path, dtype=mx.float16)
            whisper = self._models[model_name]
            mel = wa.log_mel_spectrogram(samples, n_mels=whisper.dims.n_mels, padding=wa.N_SAMPLES)
            mel = wa.pad_or_trim(mel, wa.N_FRAMES, axis=-2).astype(mx.float16)
            opts = DecodingOptions(language=language or None, without_timestamps=True, temperature=0.0, fp16=True)
            res = decode(whisper, mel, opts)
            self._last_used = time.monotonic()
            self.requests += 1
        text = res.text.strip()
        return simplified(text) if (language or "zh").startswith("zh") else text


def make_handler(engine: ASREngine):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, data: dict) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, engine.status())
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": k, "object": "model"} for k in ALIASES]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/audio/transcriptions":
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            ctype = self.headers.get("Content-Type") or ""
            body = self.rfile.read(length)
            try:
                fields, wav_data = parse_multipart(ctype, body)
                if not wav_data:
                    self._json(422, {"error": "missing audio file field"})
                    return
                text = engine.transcribe(wav_data, fields.get("model", "whisper-large-v3-turbo"), fields.get("language"))
                self._json(200, {"text": text})
            except Exception as err:  # noqa: BLE001
                self._json(500, {"error": f"{type(err).__name__}: {err}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(prog="services.asr")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ASR_PORT", "8792")))
    args = ap.parse_args()

    engine = ASREngine()

    def reaper():
        while True:
            time.sleep(30)
            engine.maybe_unload()

    threading.Thread(target=reaper, daemon=True).start()
    httpd = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"skydive-asr listening on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
