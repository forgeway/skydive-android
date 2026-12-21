"""OpenAI-compatible VLM API client (works with local `services/vlm` oMLX server or any remote cloud endpoint).

Supports HTTP and HTTPS, optional Bearer API keys, prefix-cache warm calls (`precache`), optional grammar-constrained
decoding (`structured_outputs.grammar`), and line-by-line streaming callbacks (`on_line`).
"""
from __future__ import annotations

import base64
import http.client
import json
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from . import settings as cfg_mod

DEFAULT_SERVER = "http://127.0.0.1:8791"
DEFAULT_MODEL = "Qwen4-35B-A3B-mmap"


@dataclass
class Reply:
    text: str = ""
    thinking: str = ""
    ttft: float = 0.0            # seconds to the first token (visible or thinking)
    total: float = 0.0           # seconds to the last token
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    aborted: bool = False
    error: str = ""
    usage: dict = field(default_factory=dict)


def image_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


class Model:
    def __init__(self, name: str | None = None, base: str | None = None, api_key: str | None = None,
                 thinking: bool = False, temperature: float = 0.0, timeout: float = 120.0):
        vlm_cfg = cfg_mod.load().vlm
        self.name = name or vlm_cfg.model
        self.thinking, self.temperature, self.timeout = thinking, temperature, timeout
        self.allow_grammar = vlm_cfg.grammar
        raw_url = (base or vlm_cfg.base_url or DEFAULT_SERVER).rstrip("/")
        if raw_url.endswith("/v1"):
            raw_url = raw_url[:-3]
        url = urlsplit(raw_url)
        self.scheme = url.scheme or "http"
        self.host = url.hostname or "127.0.0.1"
        self.port = url.port or (443 if self.scheme == "https" else 80)
        self.prefix = url.path.rstrip("/")
        self.api_key = vlm_cfg.api_key if api_key is None else api_key
        self.calls: list = []
        self._lock = threading.Lock()

    def _connect(self, timeout: float | None = None):
        t = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _post(self, path: str, body: dict):
        conn = self._connect()
        conn.request("POST", self.prefix + path, body=json.dumps(body), headers=self._headers())
        return conn, conn.getresponse()

    def chat(self, messages: list, *, grammar: str | None = None, max_tokens: int = 96, thinking: bool | None = None,
             cancel: threading.Event | None = None, kind: str = "decide", on_line=None) -> Reply:
        """One streamed chat completion. `on_line(line)` fires as soon as each complete line arrives."""
        lines_told = 0
        thinking = self.thinking if thinking is None else thinking
        body: dict = {
            "model": self.name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.scheme == "http" or "127.0.0.1" in self.host or "localhost" in self.host:
            body["enable_thinking"] = thinking
        if grammar and self.allow_grammar:
            body["structured_outputs"] = {"grammar": grammar}

        reply, start = Reply(), time.perf_counter()
        try:
            conn, response = self._post("/v1/chat/completions", body)
            if response.status != 200:
                reply.error = f"HTTP {response.status}: {response.read()[:300].decode(errors='replace')}"
            else:
                for raw in response:
                    if cancel is not None and cancel.is_set():
                        reply.aborted = True
                        break
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if event.get("usage"):
                        reply.usage = event["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if (piece or thought) and not reply.ttft:
                            reply.ttft = time.perf_counter() - start
                        reply.text += piece
                        reply.thinking += thought
                        if on_line and "\n" in piece:
                            whole = reply.text.split("\n")[:-1]
                            for ln in whole[lines_told:]:
                                on_line(ln)
                            lines_told = len(whole)
            conn.close()
        except (OSError, http.client.HTTPException, ValueError) as error:
            reply.error = f"{type(error).__name__}: {error}"
        reply.total = time.perf_counter() - start
        usage = reply.usage or {}
        reply.prompt_tokens = int(usage.get("prompt_tokens") or 0)
        reply.cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reply.output_tokens = int(usage.get("completion_tokens") or 0)
        with self._lock:
            self.calls.append((kind, reply))
        return reply

    def precache(self, messages: list) -> Reply:
        """Read `messages` into the server's prefix cache: the same request with one token of output."""
        return self.chat(messages, max_tokens=1, thinking=self.thinking, kind="precache")

    def loaded(self) -> bool:
        try:
            conn = self._connect(timeout=5)
            conn.request("GET", self.prefix + "/v1/models/status", headers=self._headers())
            data = json.loads(conn.getresponse().read())
            conn.close()
        except (OSError, ValueError):
            return False
        return any(m.get("id") == self.name and m.get("loaded") for m in data.get("models") or data.get("data") or [])

    def unload(self) -> None:
        try:
            conn, response = self._post(f"/v1/models/{self.name}/unload", {})
            response.read()
            conn.close()
        except OSError:
            pass
