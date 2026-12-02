"""JSON repair: the task spec, generator and scorer.

Input: a JSON document broken in the ways LLM output and hand-edited configs
usually break (trailing commas, single quotes, unquoted keys, Python literals,
comments, missing commas, missing closing brackets, a markdown fence or chatty
text around it). Output: the repaired JSON, nothing else.

Every example is made by corrupting a known-valid document, so each input has
exactly one correct answer: the original value. That is what makes the task
checkable without a human or a judge model.

Scoring (``score``):

- ``valid``: the output, stripped of surrounding whitespace, parses with
  ``json.loads``. No fence stripping: a model that wraps output in a fence
  is not following the output contract.
- ``exact``: the parsed output equals the target, compared on a canonical
  serialization so that ``1`` vs ``true`` or ``1`` vs ``1.0`` are differences.
- ``field_f1``: F1 over leaves, where a leaf is (JSON path, canonical
  value). Partial credit for a repair that loses or alters some fields.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import string
from dataclasses import asdict, dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You repair broken JSON. Return only the corrected JSON document: no code fences, no explanation. "
    "Keep every key and value from the input; change only what is needed to make it valid JSON."
)

CORRUPTIONS = ("trailing_comma", "single_quotes", "unquoted_keys", "python_literals", "comments",
               "missing_comma", "missing_closing", "markdown_fence", "chatty_wrapper")


# ------------------------------------------------------------------ canonical form and hashing
def canonical(value: Any) -> str:
    """Stable serialization that keeps int/float/bool distinct."""
    def tag(v: Any) -> Any:
        if isinstance(v, bool):
            return {"__b": v}
        if isinstance(v, int):
            return {"__i": v}
        if isinstance(v, float):
            return {"__f": repr(v)}
        if isinstance(v, dict):
            return {k: tag(x) for k, x in v.items()}
        if isinstance(v, list):
            return [tag(x) for x in v]
        return v
    return json.dumps(tag(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ document generator
_WORDS = ("alpha beta gamma delta orbit cedar harbor maple quartz river summit tundra violet willow "
          "amber basil coral dune ember fjord glacier hazel indigo juniper kelp lagoon meadow nectar").split()
_KEYS = ("id name status created_at updated_at owner tags region priority count price currency email "
         "enabled retries timeout_ms version items notes address city country zip lat lon score "
         "metadata labels source target kind level message user_id order_id sku quantity total").split()


def _word(rng: random.Random) -> str:
    return rng.choice(_WORDS)


def _string(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.55:
        return " ".join(_word(rng) for _ in range(rng.randint(1, 4)))
    if kind < 0.7:
        return f"{_word(rng)}-{rng.randint(100, 99999)}"
    if kind < 0.8:
        return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00Z"
    if kind < 0.88:
        return f"{_word(rng)}.{_word(rng)}@example.com"
    if kind < 0.94:
        return f'say "{_word(rng)}" twice'            # embedded double quotes
    return f"{_word(rng)} été café — {_word(rng)}"  # non-ASCII


def _scalar(rng: random.Random) -> Any:
    r = rng.random()
    if r < 0.4:
        return _string(rng)
    if r < 0.6:
        return rng.randint(-1000, 100000)
    if r < 0.72:
        return round(rng.uniform(-500, 5000), rng.randint(1, 3))
    if r < 0.86:
        return rng.random() < 0.5
    return None


def _value(rng: random.Random, depth: int) -> Any:
    r = rng.random()
    if depth < 3 and r < 0.18:
        return _object(rng, depth + 1)
    if depth < 3 and r < 0.3:
        n = rng.randint(0, 4)
        if rng.random() < 0.5:
            return [_scalar(rng) for _ in range(n)]
        return [_object(rng, depth + 1, small=True) for _ in range(min(n, 3))]
    return _scalar(rng)


def _object(rng: random.Random, depth: int = 0, small: bool = False) -> dict:
    n = rng.randint(1, 3) if small else rng.randint(2, 7)
    keys = rng.sample(_KEYS, n)
    return {k: _value(rng, depth) for k in keys}


def make_document(rng: random.Random) -> Any:
    doc = _object(rng)
    return [doc, _object(rng)] if rng.random() < 0.12 else doc


# ------------------------------------------------------------------ corruptions
_KEY_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)"(\s*):')


def _string_spans(text: str) -> list[tuple[int, int]]:
    """Spans of JSON string literals in valid compact JSON (quotes included)."""
    spans, i, n = [], 0, len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            spans.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return spans


def _outside_strings(text: str, pattern: str, repl) -> str:
    """Apply a regex replacement only to the parts of ``text`` outside string literals."""
    out, last = [], 0
    for a, b in _string_spans(text):
        out.append(re.sub(pattern, repl, text[last:a]))
        out.append(text[a:b])
        last = b
    out.append(re.sub(pattern, repl, text[last:]))
    return "".join(out)


def corrupt(text: str, kind: str, rng: random.Random) -> str:
    if kind == "trailing_comma":
        closers = [m.start() for m in re.finditer(r"[}\]]", text)]
        # only before a closer that ends a non-empty container
        closers = [i for i in closers if i > 0 and text[i - 1] not in "[{" and not _in_string(text, i)]
        if not closers:
            return text
        i = rng.choice(closers)
        return text[:i] + "," + text[i:]
    if kind == "single_quotes":
        spans = [(a, b) for a, b in _string_spans(text) if "'" not in text[a:b] and '\\"' not in text[a:b]]
        if not spans:
            return text
        out, last = [], 0
        for a, b in spans:
            if rng.random() < 0.7:
                out.append(text[last:a] + "'" + text[a + 1:b - 1] + "'")
            else:
                out.append(text[last:b])
            last = b
        return "".join(out) + text[last:]
    if kind == "unquoted_keys":
        return _KEY_RE.sub(lambda m: (m.group(1) + m.group(2) + ":") if rng.random() < 0.8 else m.group(0), text)
    if kind == "python_literals":
        mapping = {"true": "True", "false": "False", "null": "None"}
        return _outside_strings(text, r"\b(true|false|null)\b", lambda m: mapping[m.group(1)])
    if kind == "comments":
        commas = [m.start() for m in re.finditer(",", text) if not _in_string(text, m.start())]
        if not commas:
            return "// generated\n" + text
        i = rng.choice(commas) + 1
        note = rng.choice(["// " + _word(rng) + "\n", "/* " + _word(rng) + " */"])
        return text[:i] + " " + note + text[i:]
    if kind == "missing_comma":
        commas = [m.start() for m in re.finditer(r",(?=\s*[\"{\[\d\-tfn'A-Za-z])", text) if not _in_string(text, m.start())]
        if not commas:
            return text
        i = rng.choice(commas)
        return text[:i] + " " + text[i + 1:]
    if kind == "missing_closing":
        stripped = text.rstrip()
        k = 0
        while k < 2 and stripped and stripped[-1] in "}]":
            stripped, k = stripped[:-1], k + 1
        return stripped
    if kind == "markdown_fence":
        return "```json\n" + text + "\n```"
    if kind == "chatty_wrapper":
        pre = rng.choice(["Here is the JSON you asked for:\n", "Sure! Fixed output below.\n\n", "Result:\n"])
        post = rng.choice(["", "\n\nLet me know if you need anything else.", "\nHope this helps."])
        return pre + text + post
    raise ValueError(kind)


def _in_string(text: str, idx: int) -> bool:
    return any(a <= idx < b for a, b in _string_spans(text))


# ------------------------------------------------------------------ examples
@dataclass(frozen=True)
class Example:
    id: str
    input: str
    target: Any
    corruptions: tuple[str, ...]

    @property
    def input_hash(self) -> str:
        return sha(self.input)

    @property
    def target_hash(self) -> str:
        return sha(canonical(self.target))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["corruptions"] = list(self.corruptions)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Example":
        return cls(d["id"], d["input"], d["target"], tuple(d["corruptions"]))

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": self.input}]


def _serialize(doc: Any, rng: random.Random) -> str:
    style = rng.random()
    if style < 0.45:
        return json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    if style < 0.8:
        return json.dumps(doc, ensure_ascii=False, indent=2)
    return json.dumps(doc, ensure_ascii=False)


MAX_INPUT_CHARS = 2000  # keeps training and eval tokens bounded; ~500 tokens


def make_example(rng: random.Random, idx: str, max_tries: int = 50) -> Example:
    for _ in range(max_tries):
        doc = make_document(rng)
        text = _serialize(doc, rng)
        if len(text) > MAX_INPUT_CHARS - 80:
            continue
        kinds = tuple(sorted(rng.sample([c for c in CORRUPTIONS if c not in ("markdown_fence", "chatty_wrapper")],
                                        rng.choice([1, 1, 2, 2, 3]))))
        broken = text
        for k in kinds:  # structural first, wrappers last
            broken = corrupt(broken, k, rng)
        wrap = rng.random()
        if wrap < 0.12:
            broken, kinds = corrupt(broken, "markdown_fence", rng), kinds + ("markdown_fence",)
        elif wrap < 0.2:
            broken, kinds = corrupt(broken, "chatty_wrapper", rng), kinds + ("chatty_wrapper",)
        if broken == text:
            continue
        try:
            json.loads(broken)
            continue  # still valid JSON: not a repair task
        except json.JSONDecodeError:
            return Example(idx, broken, doc, kinds)
    raise RuntimeError("could not make an invalid example")


def make_set(name: str, n: int, seed: int) -> list[Example]:
    rng = random.Random(f"{name}:{seed}")
    return [make_example(rng, f"{name}-{i:05d}") for i in range(n)]


# ------------------------------------------------------------------ scoring
def _leaves(v: Any, path: str = "$") -> set[tuple[str, str]]:
    if isinstance(v, dict):
        if not v:
            return {(path, "{}")}
        return set().union(*(_leaves(x, f"{path}.{k}") for k, x in v.items()))
    if isinstance(v, list):
        if not v:
            return {(path, "[]")}
        return set().union(*(_leaves(x, f"{path}[{i}]") for i, x in enumerate(v)))
    return {(path, canonical(v))}


@dataclass
class Score:
    valid: bool
    exact: bool
    field_f1: float
    precision: float
    recall: float


def score(output: str | None, target: Any) -> Score:
    if output is None:
        return Score(False, False, 0.0, 0.0, 0.0)
    try:
        parsed = json.loads(output.strip())
    except (json.JSONDecodeError, ValueError):
        return Score(False, False, 0.0, 0.0, 0.0)
    exact = canonical(parsed) == canonical(target)
    got, want = _leaves(parsed), _leaves(target)
    tp = len(got & want)
    p = tp / len(got) if got else 0.0
    r = tp / len(want) if want else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return Score(True, exact, 1.0 if exact else f1, p, r)


def target_text(target: Any) -> str:
    """The training label: compact JSON, so the student learns one output style."""
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))
