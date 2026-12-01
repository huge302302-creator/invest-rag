"""E11真实模型验收，6题+同题重复10次+三类预算拒答，原始失败不覆盖。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from invest_rag.core.config import ROOT, Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.data.cninfo import CNInfoSource
from invest_rag.interfaces.cli import load_service
from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.retrieval.web import WebSearchRetriever

PRICE_SOURCE = "https://api-docs.deepseek.com/quick_start/pricing/"


def run_case(service, case):
    started = time.monotonic()
    result = service.ask(case["question"], case["filters"], enable_llm=True)
    response = AnswerResponse.from_answer(result).model_dump()
    literal_valid = all(s["excerpt"] in (s["chunk"]["parent_text"] or s["chunk"]["text"]) for s in result.sources)
    success = (result.status == case["expected"] and literal_valid
               and (result.status != "answered" or (bool(result.sources) and result.trace.get("sufficiency", {}).get("sufficient") is True)))
    return {"id": case["id"], "question": case["question"], "expected": case["expected"],
            "task_success": success, "literal_citations_valid": literal_valid,
            "wall_ms": round((time.monotonic() - started) * 1000, 1), "response": response,
            "answer_correctness": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="先缓存官方PDF与向量，准备耗时独立记录，不计入逐问延迟")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/e11_agent_loop.json")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists() and not args.prepare_only:
        raise SystemExit("结果已存在，指定新的--output保留历史失败与首轮结果")
    if not 10 <= args.repeats <= 20:
        raise SystemExit("重复次数须在10至20之间")
    if not os.getenv("RAG_LLM_API_KEY") or not os.getenv("RAG_LLM_MODEL"):
        args.output.write_text(json.dumps({"status": "not_run", "reason": "model_not_configured",
            "task_success_rate": None, "selection_validation_failure_rate": None}, indent=2), encoding="utf-8")
        raise SystemExit(2)
    os.environ["RAG_RERANKER_MODEL"] = ""
    settings = replace(Settings(), agent_enabled=True, web_enabled=False)
    service = load_service(settings)
    cases_file = ROOT / "data/eval/agent_loop.jsonl"
    cases = [json.loads(line) for line in cases_file.read_text(encoding="utf-8").splitlines()]
    preparation = []
    try:
        if args.prepare or args.prepare_only:
            source = CNInfoSource(settings.web_cache_dir)
            tool = WebSearchRetriever(source, service.retriever.encoder, settings)
            try:
                for case in cases:
                    if "prepare_query" not in case:
                        continue
                    started = time.monotonic()
                    hits = tool.retrieve(case["question"], case["filters"], search_query=case["prepare_query"])
                    preparation.append({"id": case["id"], "seconds": round(time.monotonic() - started, 3),
                                        "candidates": len(hits), "trace": tool.last_trace})
                    print(f"prepare {case['id']}: {len(hits)} candidates", flush=True)
            finally:
                source.client.close()
            (ROOT / "reports/s4-preparation.json").write_text(json.dumps(preparation, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.prepare_only:
            return
        rows = []
        for case in cases:
            row = run_case(service, case)
            rows.append(row)
            print(f"{case['id']}: {row['response']['status']} success={row['task_success']}", flush=True)
        repeats = []
        for index in range(args.repeats):
            row = run_case(service, cases[0])
            repeats.append(row)
            print(f"repeat {index + 1}/{args.repeats}: {row['response']['status']}", flush=True)
        controls = []
        for field, value in [("agent_max_retrievals", 1), ("agent_max_tokens", 1), ("agent_max_seconds", .2)]:
            limited = RAGService(service.store, service.retriever.encoder, replace(settings, **{field: value}))
            try:
                row = run_case(limited, cases[0])
                row.update(limit_field=field, limit_value=value, budget_refusal=row["response"]["status"] == "budget_exceeded")
                controls.append(row)
                print(f"budget {field}: {row['response']['status']}", flush=True)
            finally:
                limited.close()
    finally:
        service.close()
    paths = [[step["step"] for step in row["response"]["trace"]["steps"]] for row in repeats]
    all_rows = rows + repeats
    events = [e for r in all_rows for e in r["response"]["trace"].get("agent", {}).get("model_events", [])]
    invalid = sum(e["validation_failed"] for e in events)
    calls = [call for r in all_rows for call in r["response"]["trace"].get("agent", {}).get("budget", {}).get("llm_calls", [])]
    usage_complete = bool(calls) and all(c["completed"] and c["usage"] is not None for c in calls)
    inputs = sum(c["usage"]["input_tokens"] for c in calls) if usage_complete else None
    outputs = sum(c["usage"]["output_tokens"] for c in calls) if usage_complete else None
    positives = [r for r in rows if r["expected"] == "answered"]
    coverage = sum(r["task_success"] for r in positives) / len(positives)
    baseline = json.loads((ROOT / "reports/e10_web.json").read_text(encoding="utf-8"))["after_coverage"]
    checks = {"coverage_improved_over_s3": coverage > baseline,
              "all_tasks_successful": all(r["task_success"] for r in all_rows),
              "selection_validation_zero_failures": bool(events) and invalid == 0,
              "final_citations_valid": all(r["literal_citations_valid"] for r in all_rows),
              "ten_paths_identical": all(path == paths[0] for path in paths),
              "all_budget_refusals_explicit": all(r["budget_refusal"] for r in controls),
              "max_one_web_try": all(r["response"]["trace"].get("agent", {}).get("web_tries", 0) <= 1 for r in all_rows),
              "usage_recorded": usage_complete}
    report = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
              "created_at": datetime.now(timezone.utc).isoformat(),
              "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
              "working_tree_may_include_uncommitted_code": True,
              "model": os.getenv("RAG_LLM_MODEL"), "provider_host": urlsplit(os.getenv("RAG_LLM_BASE_URL", "")).hostname,
              "scope": "真实API、真实BGE、完整ask；固定开发题6条及同题10次以上重复，非盲测",
              "dataset_sha256": hashlib.sha256(cases_file.read_bytes()).hexdigest(),
              "s3_coverage": baseline, "s4_coverage": coverage,
              "task_success_rate": sum(r["task_success"] for r in rows) / len(rows),
              "selection_validation_failures": invalid, "selection_attempts": len(events),
              "selection_validation_failure_rate": invalid / len(events) if events else None,
              "average_steps": sum(len(r["response"]["trace"]["steps"]) for r in rows) / len(rows),
              "cost": {"requests_measured": len(all_rows), "llm_calls": len(calls), "input_tokens": inputs,
                       "output_tokens": outputs, "mean_total_tokens": (inputs + outputs) / len(all_rows) if usage_complete else None,
                       "mean_usd_peak_upper_estimate": (inputs * .3 + outputs * 1.2) / 1_000_000 / len(all_rows)
                           if usage_complete and os.getenv("RAG_LLM_MODEL") == "deepseek-flash" else None,
                       "pricing_source": PRICE_SOURCE, "pricing_protocol": "DeepSeek Flash峰值费率、全部输入按cache miss估计上界，非实际账单"},
              "budget": {"max_retrievals": settings.agent_max_retrievals, "max_tokens": settings.agent_max_tokens,
                         "max_seconds": settings.agent_max_seconds, "max_web_tries": 1},
              "cases": rows, "repeated_cases": repeats, "budget_controls": controls,
              "preparation": preparation, "limitations": ["自动成功指标包含状态、原文引文与词面充分性，不等于人工语义正确率",
                  "原文候选编号选择协议，逐字校验仍由原validate_selections执行", "原复制引文协议首轮失败保存在s4-first-smoke.json",
                  "模型返回原文中存在但语义不支持的数字仍需人工核验"]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": checks, "s4_coverage": coverage,
                      "task_success_rate": report["task_success_rate"], "cost": report["cost"]}, ensure_ascii=False), flush=True)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
