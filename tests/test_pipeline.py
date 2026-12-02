import asyncio
import json

import pytest

from fakes.repair_server import FakeRepairServer
from fireworks_distill import data, evaluate, teacher
from fireworks_distill.common.budget import BudgetGuard, SpendNotApproved
from fireworks_distill.common.store import JsonlStore, read_jsonl
from fireworks_distill.models import ModelSpec
from fireworks_distill.task import target_text


def spec(role, url, **kw):
    return ModelSpec(role=role, model=f"fake-{role}", base_url=url + "/v1", api_key_env=None,
                     input_per_m=kw.pop("inp", 1.0), output_per_m=kw.pop("out", 2.0), **kw)


def answers(exs):
    return {e.input: target_text(e.target) for e in exs}


def test_teacher_filters_to_verified_answers_and_caches(tmp_path):
    pool = data.make_pool(40, 9)
    cache = tmp_path / "teacher.jsonl"

    async def go():
        async with FakeRepairServer(answers(pool), accuracy=0.75, seed=1) as srv:
            g = BudgetGuard(cap_usd=1.0, approved=True)
            s1 = await teacher.generate(pool, spec("teacher", srv.url), g, cache_path=cache, log=lambda m: None)
            calls = len(srv.calls)
            s2 = await teacher.generate(pool, spec("teacher", srv.url), g, cache_path=cache, log=lambda m: None)
            return s1, s2, calls, len(srv.calls)
    s1, s2, calls1, calls2 = asyncio.run(go())
    assert s1["answered"] == 40 and 20 < s1["exact"] < 40 and s1["spend_usd_this_run"] > 0
    assert calls2 == calls1 and s2["spend_usd_this_run"] == 0  # rerun is free
    pairs = teacher.verified_pairs(pool, cache)
    assert len(pairs) == s1["exact"]
    assert all(json.loads(lbl) == e.target for e, lbl in pairs)


def test_teacher_refuses_heldout_inputs(tmp_path):
    held = data.load_heldout()[:2]
    with pytest.raises(data.OverlapError):
        asyncio.run(teacher.generate(held, spec("teacher", "http://127.0.0.1:9"), BudgetGuard(cap_usd=1, approved=True),
                                     cache_path=tmp_path / "c.jsonl", log=lambda m: None))


def test_paid_calls_need_approval(tmp_path, monkeypatch):
    monkeypatch.delenv("SPEND_APPROVED", raising=False)
    pool = data.make_pool(3, 2)
    with pytest.raises(SpendNotApproved):
        asyncio.run(teacher.generate(pool, spec("teacher", "http://127.0.0.1:9"), BudgetGuard(cap_usd=1),
                                     cache_path=tmp_path / "c.jsonl", log=lambda m: None))


def test_eval_gate_and_rescore_from_stored_outputs(tmp_path):
    held = data.load_heldout()[:60]
    out = tmp_path / "eval.jsonl"

    async def go():
        a = answers(held)
        async with FakeRepairServer(a, 0.9, seed=1) as t, FakeRepairServer(a, 0.3, seed=2) as b, \
                FakeRepairServer(a, 0.88, seed=3) as s, FakeRepairServer(a, 1.0, fence=True) as fenced:
            g = BudgetGuard(cap_usd=5, approved=True)
            st = JsonlStore(out)
            for role, srv in (("teacher", t), ("base", b), ("tuned", s), ("fenced", fenced)):
                await evaluate.run(held, spec(role, srv.url), st, g, log=lambda m: None)
            # a rerun skips finished work
            n = await evaluate.run(held, spec("tuned", s.url), st, g, done=evaluate.completed(out), log=lambda m: None)
            assert n == 0
    asyncio.run(go())
    rows = {r["role"]: r for r in evaluate.summarize(list(read_jsonl(out)), held)}
    assert rows["teacher"]["exact"] > rows["tuned"]["exact"] > rows["base"]["exact"]
    assert rows["fenced"]["valid"] == 0 and rows["fenced"]["exact"] == 0  # right answer, broken contract
    assert rows["tuned"]["usd_per_1k"] > 0 and rows["tuned"]["p50_s"] is not None
    g = evaluate.gate(list(rows.values()), 0.95)
    assert g["passed"] == (rows["tuned"]["exact"] >= 0.95 * rows["teacher"]["exact"])
    assert evaluate.gate(list(rows.values()), 0.5)["passed"]
    corr = evaluate.by_corruption(list(read_jsonl(out)), held)
    assert {c["corruption"] for c in corr} and all(0 <= c["teacher"] <= 1 for c in corr)
