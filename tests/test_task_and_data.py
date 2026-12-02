import json

import pytest

from fireworks_distill import data
from fireworks_distill.task import (CORRUPTIONS, MAX_INPUT_CHARS, Example, canonical, corrupt, make_set,
                                    score, target_text)


def test_examples_are_invalid_json_with_a_known_answer():
    ex = make_set("t", 300, 1)
    for e in ex:
        with pytest.raises(json.JSONDecodeError):
            json.loads(e.input)
        assert score(target_text(e.target), e.target).exact
        assert len(e.input) <= MAX_INPUT_CHARS
    seen = {k for e in ex for k in e.corruptions}
    assert seen == set(CORRUPTIONS)


def test_generation_is_deterministic():
    assert [e.input for e in make_set("t", 20, 3)] == [e.input for e in make_set("t", 20, 3)]
    assert make_set("t", 5, 3)[0].input != make_set("t", 5, 4)[0].input


def test_scorer_strictness_and_partial_credit():
    t = {"a": 1, "b": [True, None], "c": {"d": "x"}}
    assert score('{"c":{"d":"x"},"b":[true,null],"a":1}', t).exact          # key order irrelevant
    assert not score('{"a":1.0,"b":[true,null],"c":{"d":"x"}}', t).exact     # 1 vs 1.0
    assert not score('{"a":true,"b":[true,null],"c":{"d":"x"}}', t).exact    # 1 vs true
    s = score('{"a":1,"b":[true,null]}', t)
    assert s.valid and not s.exact and 0 < s.field_f1 < 1 and s.precision == 1.0
    assert not score("```json\n{}\n```", t).valid                            # fences break the contract
    assert not score(None, t).valid
    assert canonical({"x": [1, 2.5, False]}) == canonical({"x": [1, 2.5, False]})


def test_corruptions_never_touch_string_contents():
    doc = {"note": "true, null, false, and 'quotes'", "flag": True}
    text = json.dumps(doc)
    import random
    broken = corrupt(text, "python_literals", random.Random(0))
    assert "true, null, false" in broken and "True" in broken


def test_heldout_manifest_detects_overlap_and_tampering(tmp_path):
    h, m = tmp_path / "h.jsonl", tmp_path / "m.json"
    held = data.write_heldout(20, h, m)
    pool = data.make_pool(50, 1, m)
    assert data.assert_disjoint(pool, m) == 50
    with pytest.raises(data.OverlapError):
        data.assert_disjoint([held[3]], m)
    # same target, different broken input: still a leak
    twin = Example("x", held[0].input + " ", held[0].target, ())
    with pytest.raises(data.OverlapError):
        data.assert_disjoint([twin], m)
    h.write_text(h.read_text().replace("heldout-00001", "heldout-99999"))
    with pytest.raises(data.OverlapError):
        data.load_heldout(h, m)


def test_committed_heldout_matches_its_manifest():
    held = data.load_heldout()
    assert len(held) == 200 and len({e.input_hash for e in held}) == 200


def test_build_validates_splits_and_refuses_leaks(tmp_path, monkeypatch):
    held = data.load_heldout()
    pool = data.make_pool(30, 5)
    info = data.build([(e, target_text(e.target)) for e in pool], tmp_path, val_frac=0.2)
    assert info["train_rows"] == 24 and info["val_rows"] == 6 and info["train_tokens_est"] > 0
    rows = [json.loads(l) for l in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
    with pytest.raises(data.OverlapError):
        data.build([(held[0], target_text(held[0].target))], tmp_path)
    with pytest.raises(ValueError):
        data.validate_row({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "not json"}]})
