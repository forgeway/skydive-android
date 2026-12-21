"""TTS API client + fast `soundfile` (`libsndfile`) audio I/O.

Supports any local (`services/tts`, `:8793`) or remote OpenAI-compatible TTS endpoint (`POST /v1/audio/speech`),
decoding PCM16/PCM24/Float32 WAV, FLAC, or OGG via `soundfile`, with optional macOS `say` fallback.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import settings as cfg_mod

RATE = 16000
AUDIO = Path(__file__).resolve().parents[1] / "audio"
SYSTEM_VOICES = {"zh": "Tingting", "en": "Samantha"}


def read_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG bytes into mono float32 samples using C-backed `soundfile`."""
    arr, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, int(sr)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    arr, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, int(sr)


def wav_bytes(samples: np.ndarray, sr: int = RATE) -> bytes:
    """Encode mono or stereo float samples into PCM16 WAV bytes in memory via `soundfile`."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(samples, dtype=np.float32), int(sr), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def write_wav(path: str | Path, samples: np.ndarray, sr: int = RATE) -> None:
    sf.write(str(path), np.asarray(samples, dtype=np.float32), int(sr), format="WAV", subtype="PCM_16")


def resample_mono(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32)
    dst_len = max(1, round(len(samples) * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def tts_speech_api(text: str, language: str = "zh", *, base_url: str | None = None, api_key: str | None = None,
                   model: str | None = None, voice: str | None = None, timeout: float = 120.0) -> bytes:
    """Request audio from a local (`services/tts`) or remote OpenAI-compatible `POST /v1/audio/speech` endpoint."""
    tcfg = cfg_mod.load().tts
    url_root = (base_url or tcfg.base_url).rstrip("/")
    if url_root.endswith("/v1"):
        url_root = url_root[:-3]
    key = tcfg.api_key if api_key is None else api_key
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": model or tcfg.model,
        "input": text,
        "voice": voice or tcfg.voice,
        "language": language,
        "response_format": "wav",
    }
    req = urllib.request.Request(f"{url_root}/v1/audio/speech", data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"TTS API {e.code}: {e.read()[:240].decode(errors='replace')}") from e


@dataclass
class Utterance:
    text: str
    language: str
    samples: np.ndarray        # float32, 16 kHz, speech starts at sample 0
    speech_end: float          # seconds: the last sound; after it comes silence

    @property
    def seconds(self) -> float:
        return len(self.samples) / RATE


def synth(text: str, language: str = "zh", rate: int | None = None, pause_after: float = 1.5) -> Utterance:
    """Synthesize `text` into 16 kHz paced samples via the configured TTS API (falling back to system `say` if enabled)."""
    AUDIO.mkdir(exist_ok=True)
    tcfg = cfg_mod.load().tts
    tag = f"{tcfg.mode}|{tcfg.base_url}|{tcfg.voice}|{language}|{rate}|{text}"
    name = hashlib.sha1(tag.encode()).hexdigest()[:16]
    wav = AUDIO / f"{name}.wav"
    if not wav.exists():
        wrote = False
        if tcfg.mode != "system" and tcfg.base_url:
            try:
                raw_bytes = tts_speech_api(text, language)
                samples_in, sr_in = read_wav_bytes(raw_bytes)
                write_wav(wav, resample_mono(samples_in, sr_in, RATE), RATE)
                wrote = True
            except (OSError, RuntimeError, ValueError):
                if not tcfg.fallback_system_say:
                    raise
        if not wrote:
            sys_voice = SYSTEM_VOICES.get(language, "Tingting")
            if shutil.which("say"):
                subprocess.run(
                    [
                        "say", "-v", sys_voice,
                        *(["-r", str(rate)] if rate else []),
                        "--file-format=WAVE", f"--data-format=LEI16@{RATE}",
                        "-o", str(wav), text,
                    ],
                    check=True,
                )
            else:
                raise RuntimeError(f"TTS API at {tcfg.base_url} unreachable and system `say` is unavailable")
    samples, sr = read_wav(wav)
    if sr != RATE:
        samples = resample_mono(samples, sr, RATE)
    loud = np.flatnonzero(np.abs(samples) > 0.01)
    first, last = (int(loud[0]), int(loud[-1])) if len(loud) else (0, len(samples) - 1)
    speech = samples[max(0, first - RATE // 50): last + RATE // 50]
    return Utterance(text, language, np.concatenate([speech, np.zeros(int(pause_after * RATE), dtype="float32")]),
                     len(speech) / RATE)
