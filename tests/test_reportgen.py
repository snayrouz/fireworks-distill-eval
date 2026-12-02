import json
import os

from fireworks_distill import reportgen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_report_rebuilds_from_published_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    outputs = reportgen.OUTPUTS
    if not outputs.exists():  # fresh clone without published results: build a tiny stand-in
        import pytest
        pytest.skip("no published outputs")
    path = reportgen.generate(outputs, tmp_path)
    text = path.read_text()
    assert "Exact match by corruption type" in text and "DeepSeek V4.1 Flash, reasoning off" in text
    rows = (tmp_path / "summary.csv").read_text().splitlines()
    assert rows[0].startswith("role,") and len(rows) >= 3
    # deterministic: same inputs, same report
    again = reportgen.generate(outputs, tmp_path / "again").read_text() if (tmp_path / "again").mkdir() is None else ""
    assert again == text
