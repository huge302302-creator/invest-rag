"""真实LLM闭环并发矩阵；不重试429，成功吞吐与拒绝响应分开统计。"""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx

from invest_rag.observability.provenance import snapshot

CASES = [
    ("科大讯飞2025年董事长是谁", "科大讯飞", "2025", "刘庆峰"),
    ("贵州茅台2024年营业收入是多少", "贵州茅台", "2024", "170,899,152,276.34"),
    ("贵州茅台2023年营业收入是多少", "贵州茅台", "2023", "147,693,604,994.14"),
]


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * p
    lo, hi = math.floor(index), math.ceil(index)
    return round(values[lo] + (values[hi] - values[lo]) * (index - lo), 1)


def summarize(rows, seconds, concurrency):
    successful = [r for r in rows if r.get("quality_ok")]
    llm = [call for r in rows for call in r.get("calls", [])]
    return {"concurrency": concurrency, "requests": len(rows), "seconds": round(seconds, 3),
            "answered_and_checked": len(successful),
            "http_statuses": dict(Counter(str(r.get("http_status", "transport_error")) for r in rows)),
            "capacity_rejections": sum(r.get("http_status") == 429 for r in rows),
            "transport_errors": sum("error" in r for r in rows),
            "quality_failures": sum(r.get("http_status") == 200 and not r.get("quality_ok") for r in rows),
            "source_scope_errors": sum(r.get("scope_ok") is False and r.get("http_status") == 200 for r in rows),
            "success_qps": round(len(successful) / seconds, 3), "response_qps": round(len(rows) / seconds, 3),
            "success_p50_ms": percentile([r["wall_ms"] for r in successful], .5),
            "success_p95_ms": percentile([r["wall_ms"] for r in successful], .95),
            "success_queue_p95_ms": percentile([r["queue_ms"] for r in successful if r.get("queue_ms") is not None], .95),
            "llm_latency_p50_ms": percentile([c["latency_ms"] for c in llm if c.get("completed") and c.get("latency_ms")], .5),
            "completed_llm_calls": sum(bool(c.get("completed")) for c in llm),
            "actual_tokens": sum(c.get("usage", {}).get("total_tokens", 0) for c in llm if c.get("usage")),
            "served_models": sorted({c["served_model"] for c in llm if c.get("served_model")}),
            "worker_slots": sorted({r["worker_slot"] for r in successful if r.get("worker_slot") is not None}),
            "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=24, help="每档请求总数")
    parser.add_argument("--warmup", type=int, default=0, help="0表示按实际执行槽自动预热")
    parser.add_argument("--output", type=Path, default=Path("reports/llm-concurrency-live.json"))
    args = parser.parse_args()
    if not 1 <= args.requests <= 200 or any(not 1 <= n <= 32 for n in args.concurrency):
        parser.error("每档请求数1至200，并发数1至32")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "running", "provenance": snapshot(),
              "method": "Closed-loop HTTP requests; same 3 public-report questions; warmup excluded; no retries or answer cache.",
              "quality_scope": "Expected text and source company/year plus completed real LLM usage; not human semantic grading.",
              "levels": []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(args.output)

    with httpx.Client(base_url=args.url, trust_env=False, timeout=145,
                      limits=httpx.Limits(max_connections=max(args.concurrency), max_keepalive_connections=32)) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        report["backend"] = health.json()["backend"]
        if not report["backend"].get("llm_enabled") or not report["backend"].get("agent", {}).get("enabled"):
            raise RuntimeError("必须启用真实LLM与Agent，不能用本地摘录代替")

        def request(i):
            question, company, period, expected = CASES[i % len(CASES)]
            started = perf_counter()
            row = {"request": i, "question": question}
            try:
                response = client.post("/api/ask", json={"question": question})
                row["http_status"] = response.status_code
                body = response.json()
                row["response"] = body
                trace = body.get("trace", {})
                runtime = trace.get("agent_runtime", {})
                row.update(queue_ms=runtime.get("queue_ms"), worker_slot=runtime.get("worker_slot"),
                           trace_id=body.get("trace_id"), calls=trace.get("agent", {}).get("budget", {}).get("llm_calls", []))
                row["scope_ok"] = bool(body.get("citations")) and all(
                    c["company"] == company and c["period"] == period for c in body.get("citations", []))
                row["real_llm"] = bool(row["calls"]) and all(
                    c.get("completed") and (c.get("usage") or {}).get("total_tokens", 0) > 0
                    and c.get("served_model") for c in row["calls"])
                row["quality_ok"] = (response.status_code == 200 and body.get("status") == "answered"
                                     and body.get("mode") == "llm_narrative" and row["scope_ok"]
                                     and expected in body.get("answer", "") and row["real_llm"])
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                row["error"] = type(exc).__name__
            row["wall_ms"] = round((perf_counter() - started) * 1000, 1)
            return row

        slots = report["backend"]["agent"].get("workers", 1)
        with ThreadPoolExecutor(min(slots, max(args.concurrency))) as executor:
            report["warmup"] = list(executor.map(request, range(args.warmup or max(6, slots * 2))))
        if not all(r.get("quality_ok") for r in report["warmup"]):
            report["status"] = "warmup_failed"
            save()
            raise RuntimeError("预热未通过真实LLM/答案检查，已保留失败记录")
        for concurrency in args.concurrency:
            started = perf_counter()
            with ThreadPoolExecutor(concurrency) as executor:
                rows = list(executor.map(request, range(args.requests)))
            level = summarize(rows, perf_counter() - started, concurrency)
            ids = [r["trace_id"] for r in rows if r.get("trace_id")]
            level["unique_trace_ids"] = len(ids) == len(set(ids))
            report["levels"].append(level)
            save()
            print(json.dumps({k: v for k, v in level.items() if k != "rows"}, ensure_ascii=False), flush=True)
    report["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
