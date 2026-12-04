import csv
import importlib.util
import json
from pathlib import Path

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_human_review.py"
    spec = importlib.util.spec_from_file_location("human_review", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_empty_ratings_cannot_become_human_pass_and_gold_is_not_in_packet(tmp_path):
    tool = module()
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({"rows": [{"id": "test", "reference": "hidden expected",
        "ask": {"answer": "actual answer", "question": "question", "status": "answered", "citations": []}}]}), encoding="utf-8")
    directory = tmp_path / "review"
    tool.prepare(capture, directory)
    assert "hidden expected" not in (directory / "answers.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="尚未完成"):
        tool.score(directory)
    assert not (directory / "human-results.json").exists()
    with (directory / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tool.FIELDS)
        writer.writeheader()
        writer.writerow(dict(zip(tool.FIELDS, ["H001", "test fixture", "2", "2", "2", "NA", "fixture only"])))
    tool.score(directory)
    result = json.loads((directory / "human-results.json").read_text(encoding="utf-8"))
    assert result["rubric_means"]["refusal"] is None
    (directory / "answers.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="已被修改"):
        tool.score(directory)
