"""Model endpoints and a small OpenAI-compatible chat client.

``config/models.yaml`` names each role (teacher, base, tuned) with its
endpoint, model ID, request extras and per-token prices. Fireworks serves
everything at ``https://api.fireworks.ai/inference/v1/chat/completions``
with ``Authorization: Bearer $FIREWORKS_API_KEY``.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .common.http_stream import request

CONFIG = Path("config/models.yaml")


@dataclass
class ModelSpec:
    role: str
    model: str
    base_url: str = "https://api.fireworks.ai/inference/v1"
    api_key_env: str | None = "FIREWORKS_API_KEY"
    input_per_m: float = 0.0
    output_per_m: float = 0.0
    max_tokens: int = 2048
    temperature: float = 0.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    price_source: str | None = None

    def headers(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"model '{self.role}' needs ${self.api_key_env}")
        return {"Authorization": f"Bearer {key}"}

    def cost(self, usage: dict | None) -> float | None:
        if not usage:
            return None
        return (usage.get("prompt_tokens", 0) * self.input_per_m
                + usage.get("completion_tokens", 0) * self.output_per_m) / 1e6


def load_specs(path: Path = CONFIG) -> dict[str, ModelSpec]:
    import yaml
    raw = yaml.safe_load(path.read_text()) or {}
    return {role: ModelSpec(role=role, **cfg) for role, cfg in raw.items() if cfg and cfg.get("model")}


@dataclass
class Reply:
    content: str | None
    status: int | None
    latency_s: float
    usage: dict | None
    error: str | None
    finish_reason: str | None = None


async def chat(spec: ModelSpec, messages: list[dict], timeout: float = 300.0, retries: int = 2) -> Reply:
    body = {"model": spec.model, "messages": messages, "max_tokens": spec.max_tokens,
            "temperature": spec.temperature, **spec.extra_body}
    last = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            async with request("POST", spec.base_url.rstrip("/") + "/chat/completions", headers=spec.headers(),
                               json_body=body, read_timeout=timeout) as r:
                raw = await r.read()
                status = r.status
            dt = time.perf_counter() - t0
            if status == 200:
                d = json.loads(raw)
                ch = (d.get("choices") or [{}])[0]
                return Reply((ch.get("message") or {}).get("content"), status, dt, d.get("usage"), None,
                             ch.get("finish_reason"))
            last = Reply(None, status, dt, None, raw[:300].decode("utf-8", "replace"))
            if status not in (429, 500, 502, 503, 504):
                return last
        except Exception as exc:  # network errors are results, retried a little
            last = Reply(None, None, time.perf_counter() - t0, None, f"{type(exc).__name__}: {exc}")
        await asyncio.sleep(2 ** attempt)
    return last  # type: ignore[return-value]
