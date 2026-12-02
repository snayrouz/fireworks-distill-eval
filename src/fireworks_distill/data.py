"""Held-out set, overlap guard, and the fine-tuning dataset builder.

The held-out set is generated from its own seed namespace, written once to
``data/heldout.jsonl`` and committed with a manifest of input and target
hashes. Every training or validation file is checked against that manifest
before it can be used: any shared input or shared target is an error, so a
held-out answer can never be learned.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

from .task import SYSTEM_PROMPT, Example, canonical, make_set, sha

HELDOUT = Path("data/heldout.jsonl")
MANIFEST = Path("data/heldout.manifest.json")
HELDOUT_SEED = 20261202
CHARS_PER_TOKEN = 3.2  # planning estimate for JSON-heavy text; reported token counts use usage fields


class OverlapError(ValueError):
    pass


def write_heldout(n: int = 200, path: Path = HELDOUT, manifest: Path = MANIFEST) -> list[Example]:
    ex = make_set("heldout", n, HELDOUT_SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e.to_dict(), ensure_ascii=False) + "\n" for e in ex))
    manifest.write_text(json.dumps({
        "n": n, "seed": HELDOUT_SEED, "file_sha256": sha(path.read_text()),
        "input_hashes": sorted(e.input_hash for e in ex),
        "target_hashes": sorted(e.target_hash for e in ex)}, indent=1))
    return ex


def load_examples(path: Path) -> list[Example]:
    return [Example.from_dict(json.loads(l)) for l in path.read_text().splitlines() if l.strip()]


def load_heldout(path: Path = HELDOUT, manifest: Path = MANIFEST) -> list[Example]:
    m = json.loads(manifest.read_text())
    if sha(path.read_text()) != m["file_sha256"]:
        raise OverlapError("held-out file changed since its manifest was written")
    return load_examples(path)


def assert_disjoint(candidates: Iterable[Example], manifest: Path = MANIFEST) -> int:
    m = json.loads(manifest.read_text())
    ins, outs = set(m["input_hashes"]), set(m["target_hashes"])
    n = 0
    for e in candidates:
        n += 1
        if e.input_hash in ins:
            raise OverlapError(f"{e.id}: input also appears in the held-out set")
        if e.target_hash in outs:
            raise OverlapError(f"{e.id}: target also appears in the held-out set")
    return n


def make_pool(n: int, seed: int, manifest: Path = MANIFEST) -> list[Example]:
    """Training candidates from a different seed namespace, with any accidental
    collision with the held-out set dropped (and counted) before use."""
    m = json.loads(manifest.read_text())
    ins, outs = set(m["input_hashes"]), set(m["target_hashes"])
    out, seen = [], set()
    for e in make_set("train", n * 2, seed):
        if e.input_hash in ins or e.target_hash in outs or e.input_hash in seen:
            continue
        seen.add(e.input_hash)
        out.append(e)
        if len(out) == n:
            break
    return out


# ------------------------------------------------------------------ fine-tuning format
def sft_row(e: Example, answer: str) -> dict:
    """One line in the documented chat format: {"messages": [system, user, assistant]}."""
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": e.input},
                         {"role": "assistant", "content": answer}]}


def validate_row(row: dict) -> None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        raise ValueError("messages must be a list of at least two turns")
    roles = [m.get("role") for m in msgs]
    if any(r not in ("system", "user", "assistant", "tool") for r in roles):
        raise ValueError(f"bad role in {roles}")
    if roles[-1] != "assistant":
        raise ValueError("last turn must be the assistant's")
    if any(not isinstance(m.get("content"), str) or not m["content"] for m in msgs):
        raise ValueError("every turn needs non-empty string content")
    json.loads(msgs[-1]["content"])  # the label itself must be valid JSON


def est_tokens(row: dict) -> int:
    return int(sum(len(m["content"]) for m in row["messages"]) / CHARS_PER_TOKEN) + 4 * len(row["messages"])


def build(rows: list[tuple[Example, str]], out_dir: Path, val_frac: float = 0.1, seed: int = 7) -> dict:
    """Validate, split and write train/val JSONL. Returns token counts."""
    assert_disjoint(e for e, _ in rows)
    data = []
    for e, answer in rows:
        r = sft_row(e, answer)
        validate_row(r)
        data.append(r)
    random.Random(seed).shuffle(data)
    n_val = max(1, int(len(data) * val_frac))
    val, train = data[:n_val], data[n_val:]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", train), ("val.jsonl", val)):
        (out_dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
    return {"train_rows": len(train), "val_rows": len(val),
            "train_tokens_est": sum(est_tokens(r) for r in train),
            "val_tokens_est": sum(est_tokens(r) for r in val),
            "label_style": "compact JSON of the verified answer"}
