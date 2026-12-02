# Engineering notes

Open questions, assumptions and differences between the platform docs and the
original plan. Unconfirmed facts are marked **TODO** and kept as config.

## Platform documentation review (read 2026-12-02)

Sources: [fine-tuning overview](https://docs.fireworks.ai/fine-tuning/fine-tuning-models),
[migration from managed training](https://docs.fireworks.ai/fine-tuning/migrate-from-managed-training),
[serverless training](https://docs.fireworks.ai/fine-tuning/training-api/serverless),
[evaluating trained models](https://docs.fireworks.ai/fine-tuning/evaluating-fine-tuned-models),
[Specialized Model Inference](https://docs.fireworks.ai/serverless/specialized-model-inference/overview),
[pricing](https://fireworks.ai/pricing), and the Training API cookbook
(`fw-ai-external/cookbook`, `training/recipes/sft_loop.py`).

### Mismatches with the original plan

- **Managed SFT no longer accepts new jobs.** The plan's "submit a
  fine-tune job and poll it" step is replaced by the **Training API**: a
  Python training loop from Fireworks' cookbook that runs in the caller's
  process, with serverless (per-token, LoRA only, a short list of base
  models) or dedicated (per GPU-hour) trainers. The trained adapter is
  promoted to `accounts/<ACCOUNT_ID>/models/<NEW_MODEL_ID>`.
- **Serving the tuned model.** Serverless LoRA serving ("Specialized Model
  Inference") is in Preview, on request, and supports one base model,
  `glm-5p3-flash`, at LoRA rank ≤ 64, billed at the base model's per-token
  price with no idle cost. Any other base needs a dedicated (or preemptible,
  for evals) deployment billed per GPU-hour.
- **Tokenizer from Hugging Face.** The SFT recipe needs `tokenizer_model`
  (the base model's Hugging Face repo) and downloads it, so the training
  machine needs access to huggingface.co.
- The plan mentions structured output. JSON repair is scored on raw output
  so that "valid JSON" measures the model, not a constrained decoder; JSON
  mode can be added as a separate role later.

### Confirmed

| Topic | What the docs say | Where it lives |
|---|---|---|
| Dataset format | JSONL, one `{"messages": [...]}` per line, roles system/user/assistant/tool, OpenAI chat format, 3 to 3M lines | `data.sft_row`, `data.validate_row` |
| Dataset input to training | local JSONL file or directory, or a GCS path; not Fireworks-hosted datasets | `data/train.jsonl`, `data/val.jsonl` |
| LoRA settings | always set `lora_rank` (0 means full-parameter); serverless hosting needs rank ≤ 64 | training config |
| Inference | OpenAI-compatible `POST https://api.fireworks.ai/inference/v1/chat/completions`, Bearer key | `models.chat` |
| Prices | gpt-oss-120b $0.15 in / $0.60 out; glm-5p3-flash $0.15 / $0.50; training per 1M tokens: glm-5p3-flash $8.89, qwen3p6-35b-a3b $2.14; H100 $8/h | `config/prices-2026-12-02.yaml` |

### Design decisions

- **Teacher:** `gpt-oss-120b` on Fireworks (Apache 2.0 weights), not a
  closed model, so the training data has no terms-of-use questions.
- **Filtered distillation.** Every input has a known answer, so teacher
  outputs are kept only when exactly right; the label is the compact form
  of that answer. Teacher accuracy on the training pool is reported.
- **Leak guard.** The held-out set (200, own seed) is committed with a
  manifest of input and target hashes; any training candidate sharing either
  is rejected, and the teacher refuses held-out inputs.

### TODO

- **TODO** Training API token accounting (prefill + sampled + trained) vs
  the estimate here (characters / 3.2 per token × epochs).
- **TODO** Serving path: option A (glm-5p3-flash + Specialized Model
  Inference access) or option B (qwen3p6-35b-a3b + dedicated deployment).
