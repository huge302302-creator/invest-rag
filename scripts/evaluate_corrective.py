"""E13真实CRAG适配开发回归：检索三态、纠正、预算和引用，非论文复现。"""

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from evaluate_multi_agent import measure

from invest_rag.core.config import ROOT, Settings
from invest_rag.interfaces.cli import load_service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/e13_corrective.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    dataset = ROOT / "data/eval/corrective.jsonl"
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    service = load_service(replace(Settings(), agent_enabled=True, agent_mode="crag"))
    rows = []
    try:
        for case in cases:
            row = measure(service, case)
            rows.append(row)
            print(f"{case['id']}: {row['response']['status']} success={row['success']}", flush=True)
    finally:
        service.close()
    events = [e for r in rows for e in r["response"]["trace"].get("agent", {}).get("model_events", [])]
    failed = sum(e.get("validation_failed", False) for e in events)
    assessments = [a for r in rows for a in r["response"]["trace"].get("corrective", {}).get("assessments", [])]
    negative = [r for case, r in zip(cases, rows, strict=True) if case["expected"] != "answered"]
    calls = [c for r in rows for c in r["response"]["trace"].get("agent", {}).get("budget", {}).get("llm_calls", [])]
    known = bool(calls) and all(c["completed"] and c["usage"] is not None for c in calls)
    checks = {"all_tasks_successful": all(r["success"] for r in rows), "zero_raw_validation_failures": bool(events) and failed == 0,
              "literal_citations_valid": all(r["checks"]["literal_citations"] for r in rows),
              "no_unsupported_answers": all(r["response"]["status"] != "answered" for r in negative),
              "bounded_tools": all(len(r["response"]["trace"].get("tools", [])) <= 8 for r in rows),
              "known_usage": known, "retrieval_evaluator_exercised": bool(assessments)}
    inputs = sum(c["usage"]["input_tokens"] for c in calls) if known else None
    outputs = sum(c["usage"]["output_tokens"] for c in calls) if known else None
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed_pending_manual" if all(checks.values()) else "failed",
              "scope": "8条金融开发回归，LLM三态评价+连续原文窗精炼+受限纠正+最终反思；非原论文T5复现或盲测",
              "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "checks": checks,
              "task_success_rate": sum(r["success"] for r in rows) / len(rows), "validation_failures": failed,
              "retrieval_grade_counts": {g: sum(a["grade"] == g for a in assessments) for g in ["correct", "ambiguous", "incorrect"]},
              "cost": {"llm_calls": len(calls), "input_tokens": inputs, "output_tokens": outputs,
                       "mean_tokens": (inputs + outputs) / len(rows) if known else None},
              "manual_correctness": None, "cases": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False), flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
