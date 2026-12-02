"""Command line.

    fd pool       --n 1200                       # training candidates, checked disjoint from held-out
    fd teacher    --n 1200 --approve-spend       # teacher answers, cached; prints teacher accuracy
    fd build                                     # verified pairs -> data/train.jsonl, data/val.jsonl + cost estimate
    fd estimate-train --base accounts/fireworks/models/glm-5p3-flash --epochs 2
    fd eval       --roles base,teacher[,tuned] --approve-spend
    fd report                                    # gate + tables from stored outputs, no API calls
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import data, evaluate, teacher
from .common.budget import BudgetGuard
from .common.report import markdown_table
from .common.store import JsonlStore, read_jsonl
from .models import load_specs

LEDGER = Path("results/spend_ledger.jsonl")
EVAL = Path("results/raw/eval.jsonl")
POOL_SEED = 1


def _prices() -> dict:
    import yaml
    return yaml.safe_load(Path("config/prices-2026-12-02.yaml").read_text())


def cmd_teacher(a) -> int:
    spec = load_specs()["teacher"]
    pool = data.make_pool(a.n, POOL_SEED)
    if a.dry_run:
        print(f"{len(pool)} inputs; estimated ${teacher.estimate(pool, spec):.4f} (nothing sent)")
        return 0
    guard = BudgetGuard(ledger_path=LEDGER, approved=a.approve_spend or None)
    s = asyncio.run(teacher.generate(pool, spec, guard, concurrency=a.concurrency))
    print(json.dumps(s, indent=1))
    return 0


def cmd_build(a) -> int:
    pool = data.make_pool(a.n, POOL_SEED)
    pairs = teacher.verified_pairs(pool)
    if len(pairs) < 10:
        print(f"only {len(pairs)} verified pairs; run `fd teacher` first")
        return 1
    info = data.build(pairs, Path("data"), val_frac=a.val_frac)
    print(json.dumps(info, indent=1))
    return 0


def cmd_estimate_train(a) -> int:
    rows = [json.loads(l) for l in Path("data/train.jsonl").read_text().splitlines()]
    tokens = sum(data.est_tokens(r) for r in rows) * a.epochs
    price = _prices()["serverless_training_per_m_tokens"].get(a.base)
    if price is None:
        print(f"no training price for {a.base} in config")
        return 1
    print(f"{len(rows)} rows x {a.epochs} epochs ~ {tokens:,} tokens; at ${price}/1M ~ ${tokens / 1e6 * price:.2f} "
          f"(estimate from {data.CHARS_PER_TOKEN} chars/token; the Training API shows its own estimate)")
    return 0


def cmd_eval(a) -> int:
    specs = load_specs()
    held = data.load_heldout()[: a.limit or None]
    guard = BudgetGuard(ledger_path=LEDGER, approved=a.approve_spend or None)
    store = JsonlStore(EVAL)
    for role in a.roles.split(","):
        if role not in specs:
            print(f"role {role!r} has no model configured; skipping")
            continue
        if a.dry_run:
            print(f"{role}: {len(held)} examples, est ${evaluate.estimate(held, specs[role]):.4f}")
            continue
        asyncio.run(evaluate.run(held, specs[role], store, guard, a.concurrency, evaluate.completed(EVAL)))
    return 0 if a.dry_run else cmd_report(a)


def cmd_report(a) -> int:
    held = data.load_heldout()
    recs = list(read_jsonl(EVAL)) if EVAL.exists() else []
    rows = evaluate.summarize(recs, held)
    print(markdown_table(rows))
    print(json.dumps(evaluate.gate(rows, getattr(a, "gate", 0.95))))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fd", description="Narrow-task distillation on Fireworks: JSON repair")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("teacher"); p.add_argument("--n", type=int, default=1200)
    p.add_argument("--concurrency", type=int, default=8); p.add_argument("--approve-spend", action="store_true")
    p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_teacher)
    p = sub.add_parser("build"); p.add_argument("--n", type=int, default=1200)
    p.add_argument("--val-frac", type=float, default=0.1); p.set_defaults(fn=cmd_build)
    p = sub.add_parser("estimate-train"); p.add_argument("--base", default="accounts/fireworks/models/glm-5p3-flash")
    p.add_argument("--epochs", type=int, default=2); p.set_defaults(fn=cmd_estimate_train)
    p = sub.add_parser("eval"); p.add_argument("--roles", default="base,teacher")
    p.add_argument("--limit", type=int, default=0); p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--gate", type=float, default=0.95)
    p.add_argument("--approve-spend", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("report"); p.add_argument("--gate", type=float, default=0.95); p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
