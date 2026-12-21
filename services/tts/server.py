"""Standalone local TTS HTTP service (`127.0.0.1:8793`) speaking OpenAI's `POST /v1/audio/speech` and `/speak`.

Uses `Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit` via `mlx_audio` (with automatic idle memory unload after 300 s),
and cleanly falls back to macOS `/usr/bin/say` if `TTS_BACKEND=say` is set.
"""
from __future__ import annotations

import argparse
import gc
import http.server
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from pilot.hub import resolve_model  # noqa: E402

DEFAULT_MODEL = os.environ.get("TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")
DEFAULT_VOICE = os.environ.get("TTS_VOICE", "vivian")
IDLE_UNLOAD_SECONDS = float(os.environ.get("TTS_IDLE_UNLOAD_SECONDS", "300"))


def encode_pcm16_wav(samples: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(samples, dtype=np.float32), int(sr), format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TTSEngine:
    def __init__(self, backend: str = "auto", model_repo: str = DEFAULT_MODEL, idle_unload: float = IDLE_UNLOAD_SECONDS):
        self.model_repo = model_repo
        self.idle_unload = idle_unload
        self._model = None
        self._lock = threading.Lock()
        self._last_used: float | None = None
        self.requests = 0
        if backend == "auto":
            self.backend = "mlx-audio" if importlib.util.find_spec("mlx_audio") else "say"
        else:
            self.backend = backend

    def status(self) -> dict:
        idle = (time.monotonic() - self._last_used) if (self._last_used and self._model is not None) else None
        return {
            "ok": True,
            "backend": self.backend,
            "model": self.model_repo if self.backend == "mlx-audio" else "macos-say",
            "loaded": self._model is not None,
            "idle_seconds": round(idle, 1) if idle is not None else None,
            "requests": self.requests,
        }

    def maybe_unload(self) -> None:
        if self._model is None or self.idle_unload <= 0 or self._last_used is None:
            return
        if time.monotonic() - self._last_used < self.idle_unload:
            return
        with self._lock:
            if self._model is not None and self._last_used and time.monotonic() - self._last_used >= self.idle_unload:
                self._model = None
                gc.collect()
                try:
                    import mlx.core as mx
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                except ImportError:
                    pass

    def synthesize(self, text: str, voice: str = DEFAULT_VOICE, language: str = "auto", speed: float = 1.0) -> bytes:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty text")
        if self.backend == "mlx-audio":
            from mlx_audio.tts.utils import load_model

            with self._lock:
                if self._model is None:
                    path = resolve_model(self.model_repo)
                    self._model = load_model(path)
                speakers = []
                getter = getattr(self._model, "get_supported_speakers", None)
                if callable(getter):
                    speakers = [s.lower() for s in getter()]
                chosen = voice if (not speakers or voice.lower() in speakers) else DEFAULT_VOICE
                segments = list(
                    self._model.generate(
                        text=text,
                        voice=chosen,
                        speed=float(speed),
                        lang_code=language or "auto",
                        temperature=0.7,
                        verbose=False,
                    )
                )
                if not segments:
                    raise RuntimeError("TTS model returned no audio segments")
                audio = np.concatenate([np.asarray(s.audio, dtype=np.float32).reshape(-1) for s in segments])
                sr = int(getattr(segments[0], "sample_rate", 24000))
                self._last_used = time.monotonic()
                self.requests += 1
                return encode_pcm16_wav(audio, sr)

        # Fallback: macOS /usr/bin/say
        if not shutil.which("say"):
            raise RuntimeError("neither mlx_audio nor macOS `say` is available")
        sys_voice = "Samantha" if str(language).startswith("en") else "Tingting"
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            subprocess.run(
                ["say", "-v", sys_voice, "--file-format=WAVE", "--data-format=LEI16@24000", "-o", str(tmp_path), text],
                check=True,
            )
            self.requests += 1
            return tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)


def make_handler(engine: TTSEngine):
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
            elif self.path in ("/voices", "/v1/audio/voices"):
                self._json(200, {"voices": ["vivian", "serena", "chelsie", "ethan"]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/audio/speech", "/speak"):
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                text = body.get("input") or body.get("text") or ""
                voice = body.get("voice") or DEFAULT_VOICE
                lang = body.get("language") or body.get("lang") or "auto"
                speed = float(body.get("speed") or 1.0)
                wav_data = engine.synthesize(text, voice=voice, language=lang, speed=speed)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("X-TTS-Voice", str(voice))
                self.send_header("Content-Length", str(len(wav_data)))
                self.end_headers()
                self.wfile.write(wav_data)
            except ValueError as err:
                self._json(422, {"error": str(err)})
            except Exception as err:  # noqa: BLE001
                self._json(500, {"error": f"{type(err).__name__}: {err}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(prog="services.tts")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("TTS_PORT", "8793")))
    ap.add_argument("--backend", default=os.environ.get("TTS_BACKEND", "auto"), choices=["auto", "mlx-audio", "say"])
    args = ap.parse_args()

    engine = TTSEngine(backend=args.backend)

    def reaper():
        while True:
            time.sleep(30)
            engine.maybe_unload()

    threading.Thread(target=reaper, daemon=True).start()
    httpd = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"skydive-tts ({engine.backend}) listening on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
