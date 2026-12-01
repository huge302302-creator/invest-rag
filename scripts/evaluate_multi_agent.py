"""E12真实S4同题对照、多工具完整问答与20%人工抽检清单。"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT, Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.interfaces.cli import load_service
from invest_rag.interfaces.schemas import AnswerResponse


def measure(service, case):
    started = time.monotonic()
    answer = service.ask(case["question"], case["filters"], enable_llm=True)
    response = AnswerResponse.from_answer(answer).model_dump()
    literal = all(s["excerpt"] in (s["chunk"]["parent_text"] or s["chunk"]["text"]) for s in answer.sources)
    checks = {"expected_status": answer.status == case["expected"], "literal_citations": literal}
    if case.get("required_companies"):
        checks["all_companies"] = set(case["required_companies"]) <= {s["chunk"]["company"] for s in answer.sources}
    if case.get("required_source_type"):
        checks["source_type"] = any(s["chunk"]["source_type"] == case["required_source_type"] for s in answer.sources)
    if case.get("required_tool"):
        checks["required_tool"] = any(t["tool"] == case["required_tool"] and t["status"] == "ok" for t in answer.trace.get("tools", []))
    if case.get("required_calculation"):
        expected = case["required_calculation"]
        checks["calculation"] = any(all(c.get(k) == v for k, v in expected.items()) for c in answer.trace.get("calculations", []))
    if answer.status == "answered":
        checks["sufficient"] = bool(answer.sources) and answer.trace.get("sufficiency", {}).get("sufficient") is True
    return {"id": case["id"], "question": case["question"], "success": all(checks.values()), "checks": checks,
            "wall_ms": round((time.monotonic() - started) * 1000, 1), "response": response,
            "manual_correctness": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/e12_agent.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output以保留历史实测")
    if not os.getenv("RAG_LLM_API_KEY") or not os.getenv("RAG_LLM_MODEL"):
        raise SystemExit("E12需配置真实模型")
    dataset = ROOT / "data/eval/multi_agent.jsonl"
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    os.environ["RAG_RERANKER_MODEL"] = ""
    strict = load_service(replace(Settings(), agent_enabled=True, agent_mode="strict"))
    multi = RAGService(strict.store, strict.retriever.encoder, replace(Settings(), agent_enabled=True, agent_mode="multi"))
    rows, baseline = [], []
    try:
        for case in cases:
            old = measure(strict, case)
            baseline.append(old)
            new = measure(multi, case)
            rows.append(new)
            print(f"{case['id']}: strict={old['success']} multi={new['success']} {new['response']['status']}", flush=True)
    finally:
        strict.close()
        multi.close()
    selection_events = [e for r in rows for e in r["response"]["trace"].get("agent", {}).get("model_events", [])]
    invalid = sum(e.get("validation_failed", False) for e in selection_events)
    before = sum(r["success"] for r in baseline) / len(cases)
    after = sum(r["success"] for r in rows) / len(cases)
    calls = [c for r in rows for c in r["response"]["trace"].get("agent", {}).get("budget", {}).get("llm_calls", [])]
    known = bool(calls) and all(c["usage"] is not None and c["completed"] for c in calls)
    inputs = sum(c["usage"]["input_tokens"] for c in calls) if known else None
    outputs = sum(c["usage"]["output_tokens"] for c in calls) if known else None
    checked_tools = all(len(r["response"]["trace"].get("tools", [])) <= Settings().multi_max_tools for r in rows)
    unsupported = [r for case, r in zip(cases, rows) if case["expected"] != "answered"]
    unsupported_answer_rate = sum(r["response"]["status"] == "answered" for r in unsupported) / len(unsupported)
    auto = {"task_success_at_least_s4": after >= before, "zero_model_validation_failures": bool(selection_events) and invalid == 0,
            "final_citations_valid": all(r["checks"]["literal_citations"] for r in rows),
            "tool_limit_respected": checked_tools, "usage_known": known,
            "no_unsupported_answers": unsupported_answer_rate == 0}
    sampled = sorted(cases, key=lambda c: hashlib.sha256(("invest-rag-e12-v1:" + c["id"]).encode()).hexdigest())[:math.ceil(.2 * len(cases))]
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "automated_passed_pending_manual" if all(auto.values()) else "failed",
              "model": os.getenv("RAG_LLM_MODEL"), "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
              "scope": "真实模型及BGE，12道固定开发题，严格S4与多工具同题对照；自动指标不等于语义正确率",
              "checks": auto, "strict_task_success_rate": before, "multi_task_success_rate": after,
              "validation_failures": invalid, "validation_events": len(selection_events),
              "validation_failure_rate": invalid / len(selection_events) if selection_events else None,
              "unsupported_answer_rate": unsupported_answer_rate,
              "average_steps": sum(len(r["response"]["trace"]["steps"]) for r in rows) / len(rows),
              "cost": {"llm_calls": len(calls), "input_tokens": inputs, "output_tokens": outputs,
                       "mean_tokens": (inputs + outputs) / len(rows) if known else None,
                       "mean_usd_peak_upper_estimate": (inputs * .3 + outputs * 1.2) / 1_000_000 / len(rows) if known else None,
                       "pricing_source": "https://api-docs.deepseek.com/quick_start/pricing/", "billing_is_estimate": True},
              "strict_cases": baseline, "multi_cases": rows,
              "human_review": {"required": len(sampled), "total": len(cases), "seed": "invest-rag-e12-v1",
                               "sampled_ids": [c["id"] for c in sampled], "completed": 0, "status": "pending"},
              "limitations": ["开发集非盲测，人工答案正确性待审", "行情是带提供方时刻的快照，非报告或保证即时价格",
                              "计算操作数来自原文，但指标与单位语义仍需人工核对"]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# E12人工抽检", "", f"固定哈希抽取{len(sampled)}/{len(cases)}题，满足至少20%。评分待用户审阅，未自动填为通过。", ""]
    for case in sampled:
        row = next(r for r in rows if r["id"] == case["id"])
        lines += [f"## {case['id']} {case['question']}", "", "判定：待审。检查公司、年度、指标、单位、原文支持与派生计算。", "",
                  row["response"]["answer"], ""]
        for citation in row["response"]["citations"]:
            lines.append(f"- [{citation['company']} {citation['period']} p{citation['page']}]({citation['source_url']})，{citation['source_type']}，抓取{citation['fetched_at']}")
        lines += [""]
    review_path = ROOT / "docs" / (args.output.stem + "-manual-review.md")
    review_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": auto, "strict": before, "multi": after,
                      "human_sample": report["human_review"]}, ensure_ascii=False), flush=True)
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
