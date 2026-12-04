"""对冻结人工复核包用 LLM-as-Judge 打分（自动初筛）；不替代人工评分，也不等同人工正确率。"""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.observability.judge import judge_case, self_preference_risk
from invest_rag.observability.provenance import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("reports/human-review-current"))
    parser.add_argument("--limit", type=int, default=0, help="只评前 N 题（0=全部），用于控制调用成本")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    api_key = os.getenv("RAG_JUDGE_API_KEY") or os.getenv("RAG_LLM_API_KEY")
    base_url = os.getenv("RAG_JUDGE_BASE_URL") or os.getenv("RAG_LLM_BASE_URL")
    model = os.getenv("RAG_JUDGE_MODEL") or os.getenv("RAG_LLM_MODEL")
    system_model = os.getenv("RAG_LLM_MODEL")
    if not (api_key and base_url and model):
        raise SystemExit("缺少 judge 配置：设置 RAG_JUDGE_API_KEY/RAG_JUDGE_BASE_URL/RAG_JUDGE_MODEL，或复用 RAG_LLM_*")

    answers_path = args.directory / "answers.json"
    cases = json.loads(answers_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        cases = cases[: args.limit]

    rows, failures = [], []
    usage_total = {"input_tokens": 0, "output_tokens": 0}
    for case in cases:
        try:
            scores, usage = judge_case(case, api_key=api_key, base_url=base_url, model=model)
        except Exception as exc:  # noqa: BLE001
            failures.append({"review_id": case.get("review_id"), "error": type(exc).__name__})
            continue
        rows.append({"review_id": case.get("review_id"), **scores})
        if usage:
            usage_total["input_tokens"] += usage["input_tokens"]
            usage_total["output_tokens"] += usage["output_tokens"]

    report = {
        "status": "judge_scored" if rows and not failures else ("judge_partial" if rows else "judge_failed"),
        "kind": "llm_as_judge_first_pass",
        "not_human_correctness": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": model,
        "system_model": system_model,
        "self_preference_risk": self_preference_risk(model, system_model),
        "answers_sha256": hashlib.sha256(answers_path.read_bytes()).hexdigest(),
        "scored": len(rows),
        "failed": failures,
        "usage": usage_total,
        "provenance": snapshot(),
        "rows": rows,
    }
    output = args.output or (args.directory / "judge-ratings.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
