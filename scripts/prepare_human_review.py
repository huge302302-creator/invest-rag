"""冻结已知开发题的独立人工复核包；不把开发题或空评分称作盲测/人工通过。"""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from invest_rag.observability.provenance import snapshot

FIELDS = ["review_id", "reviewer", "correctness", "grounding", "scope_units_period", "refusal", "notes"]


def prepare(capture, destination):
    content = capture.read_bytes()
    data = json.loads(content)
    rows = list(data["rows"])
    random.Random(hashlib.sha256(content).hexdigest()).shuffle(rows)
    destination.mkdir(parents=True, exist_ok=False)
    packet, key = [], []
    for i, row in enumerate(rows, 1):
        rid = f"H{i:03}"
        # captured APIs may use nested ask responses; adapt explicitly rather than silently dropping cases.
        answer = row.get("ask", row.get("answer", row))
        if not isinstance(answer, dict) or "answer" not in answer:
            raise ValueError(f"无法识别问题 {row.get('id')} 的问答响应")
        packet.append({"review_id": rid, "question": answer.get("question", row.get("question")),
                       "answer": answer["answer"], "status": answer.get("status"),
                       "citations": answer.get("citations", [])})
        key.append({"review_id": rid, "original_id": row.get("id")})
    (destination / "answers.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    (destination / "coordinator-key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    with (destination / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({"review_id": r["review_id"]} for r in packet)
    manifest = {"status": "pending_human_review", "kind": "independent_review_of_known_development_cases",
                "independent_unseen_test": False, "human_scores": 0, "cases": len(packet),
                "capture_sha256": hashlib.sha256(content).hexdigest(), "capture_path": str(capture),
                "capture_backend": data.get("backend"), "capture_code": data.get("provenance", "unknown_historical_version"),
                "answers_sha256": hashlib.sha256((destination / "answers.json").read_bytes()).hexdigest(),
                "preparation_code": snapshot()}
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def score(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256((directory / "answers.json").read_bytes()).hexdigest() != manifest["answers_sha256"]:
        raise ValueError("冻结的答案包已被修改，必须重新发起评审")
    expected = {r["review_id"] for r in json.loads((directory / "answers.json").read_text(encoding="utf-8"))}
    with (directory / "ratings.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r["review_id"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("人工评分必须逐题完整且无重复")
    for row in rows:
        if not row["reviewer"].strip() or any(row[k] not in {"0", "1", "2", "NA"} for k in FIELDS[2:6]):
            raise ValueError("人工评分尚未完成：须填写评审姓名及每项0/1/2或NA")
        if all(row[k] == "NA" for k in FIELDS[2:6]) or not row["notes"].strip():
            raise ValueError("每题须有实质评分及判分依据")
    result = {"status": "human_review_submitted", "cases": len(rows), "reviewers": sorted({r["reviewer"] for r in rows}),
              "rubric_means": {k: (sum(int(r[k]) for r in rows if r[k] != "NA") /
                                    sum(r[k] != "NA" for r in rows)) if any(r[k] != "NA" for r in rows) else None
                               for k in FIELDS[2:6]},
              "ratings_sha256": hashlib.sha256((directory / "ratings.csv").read_bytes()).hexdigest(),
              "independent_unseen_test": False}
    (directory / "human-results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "score"])
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.capture, args.directory) if args.mode == "prepare" else score(args.directory)
