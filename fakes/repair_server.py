"""Fake OpenAI-compatible chat server that "repairs" JSON with a set accuracy.

It is given the true answers (input text -> target JSON). For each request it
returns the compact target with probability ``accuracy`` and otherwise echoes
the broken input, so pipeline tests know exactly what scores to expect.
Usage fields are filled in so cost accounting can be tested.
"""
from __future__ import annotations

import asyncio
import json
import random

from ._http import BaseServer, Request, send_json


class FakeRepairServer(BaseServer):
    def __init__(self, answers: dict[str, str], accuracy: float = 1.0, latency_s: float = 0.0,
                 error_rate: float = 0.0, fence: bool = False, seed: int = 0) -> None:
        super().__init__()
        self.answers, self.accuracy, self.latency_s = answers, accuracy, latency_s
        self.error_rate, self.fence = error_rate, fence
        self._rng = random.Random(seed)
        self.calls: list[dict] = []

    async def handle(self, req: Request, writer: asyncio.StreamWriter) -> None:
        if not req.path.rstrip("/").endswith("/chat/completions"):
            await send_json(writer, 404, {"error": "not found"})
            return
        body = req.json()
        self.calls.append(body)
        await asyncio.sleep(self.latency_s)
        if self._rng.random() < self.error_rate:
            await send_json(writer, 500, {"error": {"message": "injected"}})
            return
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        right = user in self.answers and self._rng.random() < self.accuracy
        content = self.answers[user] if right else user
        if self.fence:
            content = "```json\n" + content + "\n```"
        p = sum(len(m["content"]) for m in body["messages"]) // 3
        c = len(content) // 3
        await send_json(writer, 200, {"id": "x", "object": "chat.completion", "model": body["model"],
                                      "choices": [{"index": 0, "finish_reason": "stop",
                                                   "message": {"role": "assistant", "content": content}}],
                                      "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}})
