"""Streaming speech recognition supporting BOTH:
1) `local` / `remote` HTTP API (`POST /v1/audio/transcriptions` over persistent HTTP keep-alive connections to
   `services/asr` on `:8792` or any OpenAI / Groq / DashScope Whisper endpoint), and
2) `inprocess` direct Metal GPU execution via `mlx_whisper` (zero serialization overhead, automatic fallback when
   `mode == "local"` and the `:8792` daemon is not running).
"""
from __future__ import annotations

import difflib
import http.client
import json
import os
import queue
import threading
from threading import local as _ThreadLocal
import time
import uuid
from urllib.parse import urlsplit

import numpy as np

try:
    import mlx.core as mx
    from mlx_whisper import audio as wa
    from mlx_whisper.decoding import DecodingOptions, decode as mlx_decode
    from mlx_whisper.load_models import load_model as mlx_load_model
    HAS_MLX_WHISPER = True
except ImportError:
    HAS_MLX_WHISPER = False

try:
    from Foundation import NSString
except ImportError:
    NSString = None

from . import settings as cfg_mod
from .agent import Heard
from .hub import resolve_model
from .voice import RATE, Utterance, read_wav_bytes, wav_bytes

_PUNCT = "，。！？、,.!?;；:： \t\n"
_INPROC_MODELS: dict = {}
_GPU_LOCK = threading.Lock()
_TLS_CONN = _ThreadLocal()

REPO_ALIASES = {
    "whisper-small-mlx": "mlx-community/whisper-small-mlx",
    "whisper-large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "whisper-large-v3-turbo-q4": "mlx-community/whisper-large-v3-turbo-q4",
}


def simplified(text: str) -> str:
    """Normalize Traditional Chinese characters to Simplified Chinese when Foundation is available."""
    if NSString is None or text.isascii():
        return text
    return str(NSString.stringWithString_(text).stringByApplyingTransform_reverse_("Hant-Hans", False))


def transcribe_inprocess(samples: np.ndarray, model_name: str, language: str = "zh") -> str:
    """Direct Metal GPU transcription via `mlx_whisper` with zero WAV encoding or HTTP overhead."""
    if not HAS_MLX_WHISPER:
        raise RuntimeError("mlx_whisper is not installed; install requirements.txt or use remote/service ASR mode")
    repo = REPO_ALIASES.get(model_name, model_name)
    with _GPU_LOCK:
        if model_name not in _INPROC_MODELS:
            path = model_name if os.path.isdir(model_name) else resolve_model(repo)
            _INPROC_MODELS[model_name] = mlx_load_model(path, dtype=mx.float16)
        whisper = _INPROC_MODELS[model_name]
        mel = wa.log_mel_spectrogram(samples, n_mels=whisper.dims.n_mels, padding=wa.N_SAMPLES)
        mel = wa.pad_or_trim(mel, wa.N_FRAMES, axis=-2).astype(mx.float16)
        res = mlx_decode(whisper, mel, DecodingOptions(language=language or None, without_timestamps=True, temperature=0.0, fp16=True))
    return simplified(res.text.strip()) if (language or "zh").startswith("zh") else res.text.strip()


def _multipart_form(fields: dict[str, str], file_field: str, filename: str, content: bytes, mime: str) -> tuple[bytes, str]:
    boundary = "skydive" + uuid.uuid4().hex
    lines: list[bytes] = []
    for k, v in fields.items():
        lines.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    lines.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime}\r\n\r\n".encode()
        + content
        + b"\r\n"
    )
    lines.append(f"--{boundary}--\r\n".encode())
    return b"".join(lines), f"multipart/form-data; boundary={boundary}"


def _keepalive_post(url_root: str, path: str, body: bytes, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    parsed = urlsplit(url_root)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    full_path = parsed.path.rstrip("/") + path
    key = (scheme, host, port)

    conns = getattr(_TLS_CONN, "pool", None)
    if conns is None:
        conns = {}
        _TLS_CONN.pool = conns

    for attempt in range(2):
        conn = conns.get(key)
        if conn is None:
            conn = (http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection)(host, port, timeout=timeout)
            conns[key] = conn
        try:
            conn.request("POST", full_path, body=body, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read()
        except (OSError, http.client.HTTPException):
            conn.close()
            conns.pop(key, None)
            if attempt == 1:
                raise
    raise RuntimeError("unreachable")


def transcribe_wav_bytes(wav_data: bytes, model: str | None = None, language: str = "zh", *,
                         base_url: str | None = None, api_key: str | None = None, timeout: float = 60.0) -> str:
    """Transcribe WAV bytes via `POST /v1/audio/transcriptions` (falls back to `mlx_whisper` in-process if local server is down)."""
    acfg = cfg_mod.load().asr
    chosen_model = model or acfg.final_model
    if acfg.mode == "inprocess" and base_url is None:
        samples, _ = read_wav_bytes(wav_data)
        return transcribe_inprocess(samples, chosen_model, language)

    url_root = (base_url or acfg.base_url).rstrip("/")
    if url_root.endswith("/v1"):
        url_root = url_root[:-3]
    key = acfg.api_key if api_key is None else api_key
    fields = {"model": chosen_model, "response_format": "json"}
    if language:
        fields["language"] = language
    body, content_type = _multipart_form(fields, "file", "speech.wav", wav_data, "audio/wav")
    headers = {"Content-Type": content_type, "Connection": "keep-alive"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        status, raw = _keepalive_post(url_root, "/v1/audio/transcriptions", body, headers, timeout)
    except OSError as e:
        if acfg.mode == "local" and base_url is None and HAS_MLX_WHISPER:
            samples, _ = read_wav_bytes(wav_data)
            return transcribe_inprocess(samples, chosen_model, language)
        raise RuntimeError(f"ASR API at {url_root} unreachable: {e}") from e
    if status != 200:
        raise RuntimeError(f"ASR API {status}: {raw[:240].decode(errors='replace')}")
    payload = json.loads(raw.decode(errors="replace"))
    return simplified(str(payload.get("text") or "").strip())


def transcribe(samples: np.ndarray, model: str, language: str, *,
               mode: str | None = None, base_url: str | None = None, api_key: str | None = None) -> str:
    """Transcribe 16 kHz float32 `samples` either in-process (`mlx_whisper`) or over persistent HTTP."""
    acfg = cfg_mod.load().asr
    eff_mode = mode or acfg.mode
    if eff_mode == "inprocess" and base_url is None:
        return transcribe_inprocess(samples, model, language)
    try:
        return transcribe_wav_bytes(wav_bytes(samples, RATE), model=model, language=language, base_url=base_url, api_key=api_key)
    except RuntimeError:
        if eff_mode == "local" and base_url is None and HAS_MLX_WHISPER:
            return transcribe_inprocess(samples, model, language)
        raise


def agreed(a: str, b: str, language: str) -> str:
    """What two decodes have in common from the start, cut back to a whole word and without closing punctuation."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    same = a[:n]
    if language != "zh" and n < max(len(a), len(b)) and n and not same[-1].isspace():
        nxt = (a[n:n + 1] or b[n:n + 1])
        if nxt and not nxt.isspace() and nxt not in _PUNCT:
            same = same[: same.rfind(" ") + 1] if " " in same else ""
    return same.rstrip(_PUNCT)


def extend(sent: str, now: str) -> str:
    """`sent` (already handed on) followed by what `now` has beyond it."""
    if not sent or now.startswith(sent):
        return now
    blocks = [b for b in difflib.SequenceMatcher(None, sent, now, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return sent
    last = blocks[-1]
    cut = min(len(now), last.b + last.size + len(sent) - (last.a + last.size))
    return sent + now[cut:]


def choose_final(sent: str, final: str) -> str:
    """Keep `final` unless it dropped a code-switched tail that `sent` already agreed on."""
    if sent and len(final) < 0.75 * len(sent) and final.rstrip(_PUNCT) in sent:
        return sent
    return final


class Listener:
    """Feeds an utterance at real-time microphone pace to ASR and pushes `Heard` events onto a queue."""

    def __init__(self, partial: str | None = None, final: str | None = None,
                 step: float | None = None, endpoint: float | None = None,
                 base_url: str | None = None, api_key: str | None = None, mode: str | None = None):
        acfg = cfg_mod.load().asr
        self.partial = partial or acfg.partial_model
        self.final = final or acfg.final_model
        self.step = acfg.step_seconds if step is None else step
        self.endpoint = acfg.endpoint_seconds if endpoint is None else endpoint
        self.base_url = base_url if base_url is not None else (None if mode == "inprocess" else acfg.base_url)
        self.api_key = acfg.api_key if api_key is None else api_key
        self.mode = mode or acfg.mode
        self.decodes: list = []

    def warm(self, language: str = "zh") -> None:
        silence = np.zeros(RATE // 2, dtype="float32")
        transcribe(silence, self.partial, language, mode=self.mode, base_url=self.base_url, api_key=self.api_key)
        if self.final and self.final != self.partial:
            transcribe(silence, self.final, language, mode=self.mode, base_url=self.base_url, api_key=self.api_key)

    def listen(self, utterance: Utterance, out: "queue.Queue[Heard]", t0: float, streaming: bool = True) -> threading.Thread:
        thread = threading.Thread(target=self._run, args=(utterance, out, t0, streaming), name="listener", daemon=True)
        thread.start()
        return thread

    def _run(self, utterance: Utterance, out, t0: float, streaming: bool) -> None:
        samples, language = utterance.samples, utterance.language
        sent, previous, decoded_upto = "", "", 0.0
        while True:
            now = time.perf_counter() - t0
            if now >= utterance.speech_end + self.endpoint:
                break
            heard = min(now, utterance.seconds)
            if streaming and heard - decoded_upto >= self.step and heard > 0.3:
                started = time.perf_counter()
                text = transcribe(samples[: int(heard * RATE)], self.partial, language,
                                  mode=self.mode, base_url=self.base_url, api_key=self.api_key)
                self.decodes.append((round(heard, 2), round(time.perf_counter() - started, 3), text))
                stable = agreed(previous, text, language)
                previous, decoded_upto = text, heard
                if stable and len(extend(sent, stable)) > len(sent):
                    sent = extend(sent, stable)
                    out.put(Heard(sent, False, time.perf_counter() - t0))
            else:
                time.sleep(0.02)
        started = time.perf_counter()
        whole = samples[: int(min(utterance.seconds, utterance.speech_end + self.endpoint) * RATE)]
        text = transcribe(whole, self.final or self.partial, language,
                          mode=self.mode, base_url=self.base_url, api_key=self.api_key)
        self.decodes.append((round(len(whole) / RATE, 2), round(time.perf_counter() - started, 3), text))
        out.put(Heard(choose_final(sent, text), True, time.perf_counter() - t0))
