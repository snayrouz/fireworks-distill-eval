# fireworks-distill-eval

A pipeline for deciding whether a narrow task is worth distilling into a
small fine-tuned model on [Fireworks](https://docs.fireworks.ai/), and the
first answer it produced: for JSON repair, **no**. The untuned base model
already gets every held-out example right; what it costs is tokens and time,
and a cheaper route to those savings needs no training at all.

An independent personal project. It is not affiliated with or endorsed by
Fireworks AI; the name is used only to say what the code works with.

![exact match, output tokens and p95 latency for three configurations](results/published/charts/accuracy-tokens-latency.png)

## The problem

Fireworks' customer stories show what narrow fine-tuning can buy:
[Zeta's fine-tuned routing models](https://fireworks.ai/customers/zeta-fine-tuned-nemotron-models-case-study)
beating a closed model on tool selection at lower cost and higher speed,
[Vercel's v0 auto-fixer](https://fireworks.ai/customers/vercel-v0-code-fixing-case-study)
trained with reinforcement fine-tuning, and
[Cresta serving per-customer LoRA adapters on one base model](https://fireworks.ai/customers/cresta-knowledge-assist-multi-lora).

The harder question for a team is *before* training: does this task need
it? Fine-tuning costs money, a data pipeline and a serving decision. It pays
off when the base model fails the task, or when it passes but is too slow or
too expensive per request. This project measures that before spending on
training, with a gate that decides afterwards whether the tuned model earned
its place.

## The task

**JSON repair.** Input: a JSON document broken the way LLM output and
hand-edited configs break. Output: the repaired JSON, and nothing else.

Every example is built by corrupting a known-valid document, so each input
has exactly one right answer and scoring needs no judge model:

- **Nine corruption types**, one to four per example: trailing commas,
  single quotes, unquoted keys, Python literals (`True`/`None`), comments,
  missing commas, missing closing brackets, a markdown fence, chatty text
  around the JSON. Corruptions never touch the inside of string values.
- **Scoring**: `valid` (parses as-is; a fenced answer fails the contract),
  `exact` (type-strict equality: `1`, `1.0` and `true` differ) and
  field-level F1 over every leaf's JSON path and value.
- **A held-out set** of 200 examples from its own seed, committed with a
  manifest of input and answer hashes. Any training candidate sharing either
  is rejected, the teacher refuses held-out inputs, and editing the file
  breaks the manifest check.

## The pipeline

```
seeded generator ──▶ held-out set (200, hash manifest)          ┌──▶ base model ─────┐
        │                                                         ├──▶ teacher ────────┼──▶ stored answers ──▶ rescore ──▶ gate + report
        └──▶ training pool ──▶ teacher answers ──▶ keep only     └──▶ tuned model ────┘
             (disjoint)        (cached by hash)    exact-correct ──▶ chat-format JSONL ──▶ Training API (LoRA)
```

- **Filtered distillation.** Because every input has a known answer, teacher
  outputs are kept only when exactly right. The teacher's accuracy on the
  pool is reported, not assumed.
- **Dataset builder** in Fireworks' documented chat format
  (`{"messages": [...]}` per line), validating every row, splitting
  train/validation and estimating tokens and training cost.
- **Evaluation** stores every answer with its latency, usage and cost, so
  the gate and the report are rebuilt from stored outputs with no API calls.
  The gate passes a tuned model only if it reaches 95% of the teacher's exact
  match on the held-out set.
- **Budget guard** on every paid call: approval flag, a spending cap and a
  persistent ledger.

## Results

Measured 2026-12-02 on Fireworks serverless, 200 held-out examples per
model, external client, concurrency 8. Full report:
[`results/published/report.md`](results/published/report.md); every answer is
in [`eval_outputs.jsonl`](results/published/eval_outputs.jsonl).

| Configuration | Exact | Output tokens | of which reasoning | p50 | p95 | $ per 1k |
|---|---|---|---|---|---|---|
| GLM 5.3 Flash, 2,048-token cap | 94.0% | 686 | 538 | 2.39 s | 7.87 s | $0.375 |
| GLM 5.3 Flash, 8,192-token cap | **100.0%** | 741 | 573 | 2.19 s | 8.97 s | $0.403 |
| DeepSeek V4.1 Flash, reasoning off | 98.0% | **174** | 0 | **0.66 s** | **1.76 s** | **$0.270** |

What this shows:

- **The candidate student already solves the task.** GLM 5.3 Flash, the
  base model with serverless LoRA serving on Fireworks, got all 200 right
  once it had room to finish thinking. It beat the teacher (98%). Training
  could not raise its accuracy.
- **Its misses were a token budget, not a capability gap.** At a 2,048-token
  cap, 11 of its 12 misses stopped with `finish_reason: length` while still
  reasoning, returning empty or cut-off JSON. A benchmark that set one cap
  for every model would have reported a 6-point quality gap that isn't there.
- **The real cost is reasoning.** About 570 of GLM 5.3 Flash's ~740 output
  tokens per answer are reasoning, for answers of about 170 tokens. GLM 5.3
  Flash is thinking-only on Fireworks: `reasoning_effort: none` returns HTTP
  400.
- **Turning reasoning off elsewhere gets most of the benefit for free.**
  DeepSeek V4.1 Flash with reasoning off was 2 points less accurate, used a
  quarter of the tokens, and was 5× faster at p95, at 67% of the cost.
  Its four misses all involved missing closing brackets or single quotes.

## When distillation is worth it here

Training GLM 5.3 Flash on ~1,100 verified examples for two epochs was
estimated at **$6.13** (0.69M training tokens at $8.89 per million on the
serverless Training API). A tuned adapter can only pay for itself here by
answering without reasoning:

- If it dropped from ~740 to ~170 output tokens, it would save about
  $0.00029 per request at $0.50 per million output tokens, so **training
  breaks even after about 21,000 requests**, and p95 latency could fall from
  about 9 s toward 2 s.
- That depends on something unproven: whether a LoRA can stop a thinking-only
  model from thinking when served. Serving it also needs Fireworks' Preview
  access to serverless LoRA.
- Switching to a model that can turn reasoning off costs nothing, is 98%
  accurate today, and already captures most of the token and latency savings.

**Decision: don't train for this task.** Use DeepSeek V4.1 Flash with
reasoning off where 98% is enough, or GLM 5.3 Flash with a generous token cap
where it isn't. Distillation becomes the right tool when the base model fails
on the task (harder, domain-specific repairs), or at volumes where tens of
thousands of requests a day make the reasoning tokens matter.

## Which Fireworks option for which workload

| Workload | Fit | Evidence from this project |
|---|---|---|
| Narrow task a capable model already solves | **Serverless inference, reasoning off where the model allows it** | 98% exact at 174 tokens and 1.8 s p95; no training. |
| Same task, accuracy must be 100% | **Serverless, thinking model, generous token cap** | 100% at 8,192 tokens; at 2,048, 11 answers were cut off. |
| Base model fails, or reasoning cost matters at high volume | **Training API (serverless LoRA) + Specialized Model Inference** | Estimated $6.13 to train here; per-token serving at the base price, no idle cost; Preview access needed. |
| Many customer-specific variants of one task | **Multi-LoRA on one deployment** | Not exercised here. |
| Offline bulk repair | **Batch inference** (documented at 50% of serverless prices) | Not exercised here. |

## What the runs caught

- **Managed SFT is gone.** Fireworks' docs say managed SFT and DPO no longer
  accept new jobs; training now runs through the Training API, a Python loop
  from Fireworks' cookbook. The pipeline's dataset builder writes that
  format; the training step was planned around it and not run.
- **Listed is not callable.** `gpt-oss-120b` appeared in the account's model
  list but returned 404 on every call, so the teacher became DeepSeek V4.1
  Flash.
- **Thinking-only models need their own token budget**, as above.

## Run it

```bash
pip install -e '.[dev]'           # pyyaml, pytest
make test                         # 34 tests: generator, scorer, leak guard, teacher, eval gate, report
make test-offline                 # same, with only loopback networking (Linux)
python -m fireworks_distill.reportgen   # rebuild the report from stored answers, no API calls

export FIREWORKS_API_KEY=...      # never committed; see .env.example
fd eval --roles base,base_8k,teacher --dry-run       # spend estimate, sends nothing
fd eval --roles base,base_8k,teacher --approve-spend # 200 answers per role
fd teacher --n 1200 --approve-spend                  # training data, cached by input hash
fd build                                             # verified pairs -> data/train.jsonl, data/val.jsonl
fd estimate-train --base accounts/fireworks/models/glm-5p3-flash --epochs 2
```

(`PYTHONPATH=src:.` and `python -m fireworks_distill.cli` if not installed.)
Paid calls are refused without `--approve-spend` or `SPEND_APPROVED=1` and
stop at `MAX_SPEND_USD` (default $5).

**Cost:** everything in this README cost **$0.21**: three configurations ×
200 answers plus probes.

## What I would change at larger scale

- **A harder, domain-specific task**, where the base model fails, to
  exercise the training half end to end.
- **Streaming evaluation** to separate time to first token from total time,
  and a token cap chosen per model from its own output distribution.
- **Measure whether training can switch thinking off**, by training on
  answers with an empty reasoning block and checking reasoning tokens on the
  held-out set, before committing to a thinking-only base.
- **Error analysis as a dataset**: the teacher's misses (missing brackets
  plus single quotes) are the examples worth adding to training.

## Layout

```
src/fireworks_distill/
  task.py        generator, nine corruptions, scorer
  data.py        held-out set and manifest, leak guard, chat-format dataset builder
  teacher.py     teacher answers, cached and filtered to exactly-correct
  evaluate.py    per-answer evaluation, summaries, gate
  models.py      OpenAI-compatible client and model config
  reportgen.py, cli.py
  common/        budget guard, cost, metrics, report helpers, HTTP client
fakes/           fake chat server that repairs with a set accuracy
data/            held-out set and manifest (training data is generated, not committed)
config/          model roles and dated prices
results/published/ report, summary, chart, every stored answer
NOTES.md         documentation review, mismatches, findings
```

## Reproducing and publishing

Results are measurements of these runs on 2026-12-02, not general claims
about any model. The held-out set, prompts, model settings and prices are in
this repository. **Before publishing:** a third-party capture of Fireworks'
terms of service (July 2026) includes a restriction on using the service
"for benchmarking or competitive analysis of the Service". Read the current
terms before making this repository public.

## License

MIT
