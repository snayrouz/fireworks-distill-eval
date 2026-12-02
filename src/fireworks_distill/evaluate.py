"""Evaluation and the gate.

Every role (base, tuned, teacher) answers every held-out example once. Each
answer is stored as one JSONL record (model, example ID, output, latency,
usage, score), so the gate and report regenerate from stored outputs without
new API calls (``rescore``).

Gate: the tuned model passes if its exact-match rate is at least
``gate_fraction`` (default 0.95) of the teacher's on the same held-out set.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .common.budget import BudgetGuard
from .common.cost import cost_per_1k_requests
from .common.metrics import percentile
from .common.store import JsonlStore, read_jsonl
from .models import ModelSpec, chat
from .task import Example, score


def estimate(examples: list[Example], spec: ModelSpec, out_tokens_per_ex: int = 400) -> float:
    tin = sum(len(e.input) / 3 + 120 for e in examples)
    return (tin * spec.input_per_m + len(examples) * out_tokens_per_ex * spec.output_per_m) / 1e6


async def run(examples: list[Example], spec: ModelSpec, store: JsonlStore, guard: BudgetGuard,
              concurrency: int = 8, done: set[str] | None = None, log=print) -> int:
    done = done or set()
    todo = [e for e in examples if (spec.role, e.id) not in done]
    if not todo:
        return 0
    est = estimate(todo, spec)
    log(f"eval {spec.role} ({spec.model}): {len(todo)} examples, est ${est:.4f}")
    sem = asyncio.Semaphore(concurrency)
    spent = 0.0

    async def one(e: Example) -> None:
        nonlocal spent
        async with sem:
            r = await chat(spec, e.messages())
        s = score(r.content, e.target)
        c = spec.cost(r.usage)
        spent += c or 0.0
        store.append({"type": "eval", "role": spec.role, "model": spec.model, "example_id": e.id,
                      "corruptions": list(e.corruptions), "status": r.status, "error": r.error,
                      "output": r.content, "finish_reason": r.finish_reason, "latency_s": r.latency_s,
                      "usage": r.usage, "cost_usd": c, "valid": s.valid, "exact": s.exact,
                      "field_f1": s.field_f1}, target=spec.role)

    with guard.guard(est, f"eval:{spec.role}:{len(todo)}") as ctx:
        await asyncio.gather(*(one(e) for e in todo))
        ctx["actual_usd"] = spent
    return len(todo)


def completed(paths) -> set[tuple[str, str]]:
    try:
        return {(r["role"], r["example_id"]) for r in read_jsonl(paths) if r.get("type") == "eval" and r.get("status") == 200}
    except FileNotFoundError:
        return set()


def summarize(records: list[dict], heldout: list[Example]) -> list[dict]:
    """One row per role, from stored records. Rescores outputs, so the scorer
    is the single source of truth even if it changes after the run."""
    by_id = {e.id: e for e in heldout}
    latest: dict[tuple[str, str], dict] = {}
    for r in records:
        if r.get("type") == "eval" and r["example_id"] in by_id:
            latest[(r["role"], r["example_id"])] = r  # last answer per (role, example) wins
    rows = []
    for role in sorted({k[0] for k in latest}):
        recs = [v for (ro, _), v in latest.items() if ro == role]
        scores = [score(r["output"], by_id[r["example_id"]].target) for r in recs]
        ok = [r for r in recs if r["status"] == 200]
        lat = [r["latency_s"] for r in ok]
        cost = sum(r["cost_usd"] or 0 for r in recs)
        rows.append({
            "role": role, "model": recs[0]["model"], "n": len(recs), "http_ok": len(ok),
            "exact": sum(s.exact for s in scores) / len(recs), "valid": sum(s.valid for s in scores) / len(recs),
            "field_f1": sum(s.field_f1 for s in scores) / len(recs),
            "p50_s": percentile(lat, 50), "p95_s": percentile(lat, 95),
            "usd_per_1k": cost_per_1k_requests(cost, len(recs)),
            "avg_out_tokens": (sum((r.get("usage") or {}).get("completion_tokens", 0) for r in ok) / len(ok)) if ok else None,
        })
    return rows


def by_corruption(records: list[dict], heldout: list[Example]) -> list[dict]:
    by_id = {e.id: e for e in heldout}
    agg: dict[tuple[str, str], list[bool]] = {}
    for r in records:
        if r.get("type") != "eval" or r["example_id"] not in by_id:
            continue
        ex = score(r["output"], by_id[r["example_id"]].target).exact
        for c in by_id[r["example_id"]].corruptions:
            agg.setdefault((r["role"], c), []).append(ex)
    kinds = sorted({c for _, c in agg})
    roles = sorted({ro for ro, _ in agg})
    return [{"corruption": c, **{ro: (sum(agg[(ro, c)]) / len(agg[(ro, c)]) if (ro, c) in agg else None) for ro in roles},
             "n": len(agg.get((roles[0], c), [])) if roles else 0} for c in kinds]


def gate(rows: list[dict], fraction: float = 0.95) -> dict:
    t = next((r for r in rows if r["role"] == "teacher"), None)
    s = next((r for r in rows if r["role"] == "tuned"), None)
    if not t or not s:
        return {"passed": None, "reason": "need both teacher and tuned results"}
    need = fraction * t["exact"]
    return {"passed": s["exact"] >= need, "tuned_exact": s["exact"], "teacher_exact": t["exact"],
            "required": need, "fraction": fraction}
