"""Teacher data: ask a large model to repair each training input, keep only
answers that are verifiably correct, and cache everything by input hash.

Because every input has a known answer, teacher outputs are filtered rather
than trusted: an answer is kept only if it scores ``exact``. The kept label is
the compact serialization of that verified answer, so the student learns one
output style. The teacher's accuracy on the pool is itself a result.

Reruns cost nothing: any input already in ``data/cache/teacher.jsonl`` is
skipped.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .common.budget import BudgetGuard
from .data import assert_disjoint
from .models import ModelSpec, Reply, chat
from .task import Example, score, target_text

CACHE = Path("data/cache/teacher.jsonl")


def load_cache(path: Path = CACHE) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                out[r["input_hash"]] = r
            except (json.JSONDecodeError, KeyError):
                continue  # a crash mid-write leaves one bad line; skip it
    return out


def estimate(examples: list[Example], spec: ModelSpec, out_tokens_per_ex: int = 600) -> float:
    """Upper-ish bound: input chars/3 tokens, plus reasoning and answer tokens."""
    tin = sum(len(e.input) / 3 + 120 for e in examples)
    return (tin * spec.input_per_m + len(examples) * out_tokens_per_ex * spec.output_per_m) / 1e6


async def generate(examples: list[Example], spec: ModelSpec, guard: BudgetGuard, concurrency: int = 8,
                   cache_path: Path = CACHE, log=print) -> dict:
    assert_disjoint(examples)  # never send a held-out item to the teacher for training
    cache = load_cache(cache_path)
    todo = [e for e in examples if e.input_hash not in cache]
    est = estimate(todo, spec)
    log(f"teacher: {len(examples)} inputs, {len(examples) - len(todo)} cached, {len(todo)} to call, est ${est:.4f}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    spent = 0.0

    async def one(e: Example, fh) -> None:
        nonlocal spent
        async with sem:
            r: Reply = await chat(spec, e.messages())
        s = score(r.content, e.target)
        c = spec.cost(r.usage) or 0.0
        spent += c
        rec = {"input_hash": e.input_hash, "id": e.id, "model": spec.model, "status": r.status,
               "error": r.error, "content": r.content, "usage": r.usage, "latency_s": r.latency_s,
               "valid": s.valid, "exact": s.exact, "field_f1": s.field_f1, "cost_usd": c}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()

    with guard.guard(est, f"teacher:{len(todo)}") as ctx, open(cache_path, "a") as fh:
        await asyncio.gather(*(one(e, fh) for e in todo))
        ctx["actual_usd"] = spent
    cache = load_cache(cache_path)
    rows = [cache[e.input_hash] for e in examples if e.input_hash in cache]
    ok = [r for r in rows if r["status"] == 200]
    return {"inputs": len(examples), "answered": len(ok), "exact": sum(r["exact"] for r in ok),
            "valid": sum(r["valid"] for r in ok),
            "teacher_exact_rate": (sum(r["exact"] for r in ok) / len(ok)) if ok else None,
            "spend_usd_this_run": spent,
            "usage_tokens": sum((r.get("usage") or {}).get("total_tokens", 0) for r in rows)}


def verified_pairs(examples: list[Example], cache_path: Path = CACHE) -> list[tuple[Example, str]]:
    """(example, label) for every input the teacher got exactly right."""
    cache = load_cache(cache_path)
    return [(e, target_text(e.target)) for e in examples
            if cache.get(e.input_hash, {}).get("exact")]
