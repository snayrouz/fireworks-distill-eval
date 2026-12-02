"""Rebuild the results report from stored model outputs only.

    PYTHONPATH=src python -m fireworks_distill.reportgen

Reads ``results/published/eval_outputs.jsonl`` (every model answer on the
held-out set, with usage and latency), rescoring each answer with the current
scorer, and writes ``results/published/report.md``, ``summary.csv`` and a chart.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import data, evaluate
from .common.report import markdown_table
from .common.store import read_jsonl

PUBLISHED = Path("results/published")
OUTPUTS = PUBLISHED / "eval_outputs.jsonl"
LABELS = {"base": "GLM 5.3 Flash, 2,048-token cap", "base_8k": "GLM 5.3 Flash, 8,192-token cap",
          "teacher": "DeepSeek V4.1 Flash, reasoning off", "tuned": "GLM 5.3 Flash + LoRA"}


def publish_outputs(raw: Path = Path("results/raw/eval.jsonl"), out: Path = OUTPUTS) -> int:
    """Copy eval records to the published file, keeping only fields the report needs."""
    keep = ("role", "model", "example_id", "corruptions", "status", "output", "finish_reason",
            "latency_s", "usage", "cost_usd", "ts")
    rows = [{k: r.get(k) for k in keep} for r in read_jsonl(raw) if r.get("type") == "eval"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return len(rows)


def chart(rows: list[dict], path: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), dpi=120)
    names = [LABELS.get(r["role"], r["role"]).replace(", ", "\n") for r in rows]
    for ax, key, title, fmt in [(axes[0], "exact", "exact match on 200 held-out", "{:.0%}"),
                                (axes[1], "avg_out_tokens", "output tokens per answer", "{:.0f}"),
                                (axes[2], "p95_s", "p95 latency (s)", "{:.1f}")]:
        vals = [r[key] or 0 for r in rows]
        bars = ax.barh(names, vals, color=["#4C78A8", "#72B7B2", "#F58518", "#54A24B"][: len(rows)])
        for b, v in zip(bars, vals):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.25)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def generate(outputs: Path = OUTPUTS, out_dir: Path = PUBLISHED, gate_fraction: float = 0.95) -> Path:
    held = data.load_heldout()
    recs = [{**r, "type": "eval"} for r in read_jsonl(outputs)]
    rows = evaluate.summarize(recs, held)
    order = {"base": 0, "base_8k": 1, "teacher": 2, "tuned": 3}
    rows.sort(key=lambda r: order.get(r["role"], 9))
    for r in rows:
        r["label"] = LABELS.get(r["role"], r["role"])
        rr = [x for x in recs if x["role"] == r["role"]]
        r["cut_off_by_cap"] = sum(1 for x in rr if x.get("finish_reason") == "length")
        rt = [((x.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") for x in rr]
        rt = [t for t in rt if t is not None]
        r["avg_reasoning_tokens"] = sum(rt) / len(rt) if rt else None
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    png = chart(rows, out_dir / "charts" / "accuracy-tokens-latency.png")
    dates = sorted({str(x.get("ts", ""))[:10] for x in recs})
    cols = ["label", "exact", "valid", "field_f1", "avg_out_tokens", "avg_reasoning_tokens", "p50_s", "p95_s",
            "usd_per_1k", "cut_off_by_cap"]
    heads = {"label": "model", "avg_out_tokens": "out tokens", "avg_reasoning_tokens": "of which reasoning",
             "p50_s": "p50 s", "p95_s": "p95 s", "usd_per_1k": "$ / 1k", "cut_off_by_cap": "hit token cap"}
    lines = ["# JSON repair on Fireworks: held-out results", "",
             "Rebuilt from `eval_outputs.jsonl` by `python -m fireworks_distill.reportgen`; every answer is "
             "rescored with the current scorer. Measurements of these runs, not general claims about any model.", "",
             f"- Held-out set: 200 examples (`data/heldout.jsonl`, manifest-checked)",
             f"- Answers recorded: {len(recs)}; one per model per example",
             "- Latency: end-to-end per request from an external client, non-streaming, concurrency 8",
             "- Cost: usage tokens × list prices in `config/prices-2026-12-02.yaml`", "",
             markdown_table(rows, cols, heads),
             f"![accuracy, tokens and latency](charts/{png.name})" if png else "", "",
             "## Exact match by corruption type", "",
             markdown_table(evaluate.by_corruption(recs, held)), "",
             "## Gate", "", "```", json.dumps(evaluate.gate(rows, gate_fraction), indent=1), "```"]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    n = publish_outputs() if Path("results/raw/eval.jsonl").exists() else 0
    print(f"published {n} answers" if n else "using existing published answers")
    print(generate())
