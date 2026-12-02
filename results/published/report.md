# JSON repair on Fireworks: held-out results

Rebuilt from `eval_outputs.jsonl` by `python -m fireworks_distill.reportgen`; every answer is rescored with the current scorer. Measurements of these runs, not general claims about any model.

- Held-out set: 200 examples (`data/heldout.jsonl`, manifest-checked)
- Answers recorded: 600; one per model per example
- Latency: end-to-end per request from an external client, non-streaming, concurrency 8
- Cost: usage tokens × list prices in `config/prices-2026-12-02.yaml`

| model | exact | valid | field_f1 | out tokens | of which reasoning | p50 s | p95 s | $ / 1k | hit token cap |
|---|---|---|---|---|---|---|---|---|---|
| GLM 5.3 Flash, 2,048-token cap | 0.940 | 0.940 | 0.940 | 686.340 | 538.130 | 2.386 | 7.870 | 0.375 | 11 |
| GLM 5.3 Flash, 8,192-token cap | 1.000 | 1.000 | 1.000 | 741.465 | 573.375 | 2.194 | 8.971 | 0.403 | 0 |
| DeepSeek V4.1 Flash, reasoning off | 0.980 | 0.995 | 0.980 | 174.430 | 0 | 0.659 | 1.755 | 0.270 | 0 |

![accuracy, tokens and latency](charts/accuracy-tokens-latency.png)

## Exact match by corruption type

| corruption | base | base_8k | teacher | n |
|---|---|---|---|---|
| chatty_wrapper | 0.938 | 1.000 | 1.000 | 16 |
| comments | 0.900 | 1.000 | 1.000 | 40 |
| markdown_fence | 0.950 | 1.000 | 0.950 | 20 |
| missing_closing | 0.926 | 1.000 | 0.944 | 54 |
| missing_comma | 0.932 | 1.000 | 0.973 | 73 |
| python_literals | 0.966 | 1.000 | 0.983 | 58 |
| single_quotes | 0.922 | 1.000 | 0.961 | 51 |
| trailing_comma | 0.936 | 1.000 | 1.000 | 47 |
| unquoted_keys | 0.898 | 1.000 | 1.000 | 59 |


## Gate

```
{
 "passed": null,
 "reason": "need both teacher and tuned results"
}
```
