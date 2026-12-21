"""Unified local/remote service configuration (`config.json`, falling back to `config.example.json` + env overrides).

Every heavy dependency (VLM, ASR, TTS, Android device) is reached over an API or socket endpoint so each capability
can point at either a local service under `services/<name>/` or any remote OpenAI-compatible cloud endpoint.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class VLMSettings:
    mode: str = "local"
    base_url: str = "http://127.0.0.1:8791"
    api_key: str = ""
    model: str = "Qwen4-35B-A3B-mmap"
    grammar: bool = True


@dataclass
class ASRSettings:
    mode: str = "local"
    base_url: str = "http://127.0.0.1:8792"
    api_key: str = ""
    partial_model: str = "whisper-small-mlx"
    final_model: str = "whisper-large-v3-turbo"
    step_seconds: float = 0.3
    endpoint_seconds: float = 0.6


@dataclass
class TTSSettings:
    mode: str = "local"
    base_url: str = "http://127.0.0.1:8793"
    api_key: str = ""
    model: str = "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
    voice: str = "vivian"
    fallback_system_say: bool = True


@dataclass
class AndroidSettings:
    mode: str = "local"
    adb: str = "adb"
    adb_server_socket: str = ""
    serial: str = ""
    avd: str = ""


@dataclass
class ServiceConfig:
    vlm: VLMSettings
    asr: ASRSettings
    tts: TTSSettings
    android: AndroidSettings


def _pick(data: dict, cls):
    allowed = cls.__dataclass_fields__.keys()
    return cls(**{k: v for k, v in (data or {}).items() if k in allowed})


def load(path: str | Path | None = None) -> ServiceConfig:
    """Load service endpoints from `config.json` (else `config.example.json`), then apply `SKYDIVE_*` env overrides."""
    cfg_path = Path(path or os.environ.get("SKYDIVE_CONFIG") or (ROOT / "config.json"))
    if not cfg_path.is_file():
        cfg_path = ROOT / "config.example.json"
    raw = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}

    vlm = _pick(raw.get("vlm", {}), VLMSettings)
    asr = _pick(raw.get("asr", {}), ASRSettings)
    tts = _pick(raw.get("tts", {}), TTSSettings)
    android = _pick(raw.get("android", {}), AndroidSettings)

    # Environment variable overrides (convenient for CI, scripts, and temporary remote endpoints)
    if os.environ.get("SKYDIVE_VLM_URL") or os.environ.get("VP_SERVER"):
        vlm.base_url = os.environ.get("SKYDIVE_VLM_URL") or os.environ["VP_SERVER"]
    if os.environ.get("SKYDIVE_VLM_KEY"):
        vlm.api_key = os.environ["SKYDIVE_VLM_KEY"]
    if os.environ.get("SKYDIVE_VLM_MODEL"):
        vlm.model = os.environ["SKYDIVE_VLM_MODEL"]

    if os.environ.get("SKYDIVE_ASR_URL"):
        asr.base_url = os.environ["SKYDIVE_ASR_URL"]
    if os.environ.get("SKYDIVE_ASR_KEY"):
        asr.api_key = os.environ["SKYDIVE_ASR_KEY"]
    if os.environ.get("SKYDIVE_ASR_PARTIAL_MODEL"):
        asr.partial_model = os.environ["SKYDIVE_ASR_PARTIAL_MODEL"]
    if os.environ.get("SKYDIVE_ASR_FINAL_MODEL"):
        asr.final_model = os.environ["SKYDIVE_ASR_FINAL_MODEL"]

    if os.environ.get("SKYDIVE_TTS_URL"):
        tts.base_url = os.environ["SKYDIVE_TTS_URL"]
    if os.environ.get("SKYDIVE_TTS_KEY"):
        tts.api_key = os.environ["SKYDIVE_TTS_KEY"]
    if os.environ.get("SKYDIVE_TTS_VOICE"):
        tts.voice = os.environ["SKYDIVE_TTS_VOICE"]

    if os.environ.get("SKYDIVE_ADB_SOCKET") or os.environ.get("ADB_SERVER_SOCKET"):
        android.adb_server_socket = os.environ.get("SKYDIVE_ADB_SOCKET") or os.environ["ADB_SERVER_SOCKET"]
    if os.environ.get("SKYDIVE_SERIAL"):
        android.serial = os.environ["SKYDIVE_SERIAL"]
    if os.environ.get("SKYDIVE_AVD"):
        android.avd = os.environ["SKYDIVE_AVD"]

    return ServiceConfig(vlm=vlm, asr=asr, tts=tts, android=android)
