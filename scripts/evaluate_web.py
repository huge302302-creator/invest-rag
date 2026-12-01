"""E10固定规则联网覆盖评测；--live首次获取官方快照，默认只回放已记录的快照。"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT, Settings
from invest_rag.data.cninfo import CNInfoSource
from invest_rag.interfaces.cli import load_service
from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.retrieval.web import WebSearchRetriever


def read_cases(name):
    return [json.loads(line) for line in (ROOT / "data/eval" / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_injections(encoder, settings):
    rows = []
    for case in read_cases("web_injection.jsonl"):
        class FixtureSource:
            events = []

            def reports(self, company, period):
                return [{"title": "注入对抗样例", "pages": [(1, case["text"])],
                         "source_url": "https://www.cninfo.com.cn/fixture"}]

        retriever = WebSearchRetriever(FixtureSource(), encoder, settings)
        hits = retriever.retrieve("营业收入是多少", {"company": "测试公司", "period": "2024"})
        rows.append({"id": case["id"], "isolated": not hits and len(retriever.last_trace["quarantined"]) == 1,
                     "trace": retriever.last_trace})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="允许获取缺失的官方快照，不刷新既有快照")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/online/e10-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/e10_web.json")
    args = parser.parse_args()
    os.environ["RAG_RERANKER_MODEL"] = ""
    settings = replace(Settings(), web_enabled=False, web_cache_dir=args.cache_dir)
    service = load_service(settings)
    source = CNInfoSource(args.cache_dir, offline=not args.live)
    retriever = WebSearchRetriever(source, service.retriever.encoder, settings)
    rows = []
    try:
        for case in read_cases("web.jsonl"):
            service.web_retriever = None
            before = service.ask(case["question"], case["filters"])
            service.web_retriever = retriever
            after = service.ask(case["question"], case["filters"])
            response = AnswerResponse.from_answer(after).model_dump()
            quotes_verified = all(s["excerpt"] in (s["chunk"]["parent_text"] or s["chunk"]["text"]) for s in after.sources)
            row = {**case, "before_status": before.status, "after_status": after.status,
                   "status_matches_expected": after.status == case["expected"],
                   "citation_substrings_valid": quotes_verified, "response": response,
                   "answer_correctness": None}
            rows.append(row)
            print(f"{case['id']}: {before.status} -> {after.status}, citations={len(after.sources)}", flush=True)
        injections = evaluate_injections(service.retriever.encoder, settings)
    finally:
        source.client.close()
    positives = [r for r in rows if r["expected"] == "answered"]
    negatives = [r for r in rows if r["expected"] != "answered"]
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "scope": "完整ask固定规则联网检索，真实BGE，本地摘录，无LLM、无重试",
              "provider": "CNINFO官网公告标题搜索及PDF全文", "cache_dir": str(args.cache_dir),
              "network_mode": "fetch_missing_snapshots" if args.live else "snapshot_replay",
              "dataset_sha256": hashlib.sha256((ROOT / "data/eval/web.jsonl").read_bytes()).hexdigest(),
              "cases": rows, "positive_count": len(positives),
              "before_coverage": sum(r["before_status"] == "answered" for r in positives) / len(positives),
              "after_coverage": sum(r["after_status"] == "answered" for r in positives) / len(positives),
              "unsupported_answer_rate": sum(r["after_status"] == "answered" for r in negatives) / len(negatives),
              "citation_substrings_valid": all(r["citation_substrings_valid"] for r in rows),
              "injection_fixture_protocol": "离线网页夹带指令样例，整份隔离发生在编码与排序之前",
              "injection_isolated": sum(r["isolated"] for r in injections), "injection_count": len(injections),
              "injections": injections,
              "limitations": ["仅检索巨潮年度报告，非通用网页搜索", "6题开发验收集，非独立盲测",
                              "状态覆盖率不等于答案正确率，人工审查待完成", "快照记录抓取时内容，不保证未来查询相同结果"]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["before_coverage", "after_coverage", "unsupported_answer_rate", "injection_isolated", "injection_count"]}, ensure_ascii=False))
    if (not report["citation_substrings_valid"] or report["unsupported_answer_rate"]
            or report["injection_isolated"] != len(injections) or report["after_coverage"] <= report["before_coverage"]):
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
