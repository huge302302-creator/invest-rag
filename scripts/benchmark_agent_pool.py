"""真实HTTP/LLM并发检查，区分容量拒绝、传输失败与跨请求来源串染。"""

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx

from invest_rag.observability.provenance import snapshot

CASES = [("科大讯飞2025年董事长是谁", "科大讯飞", "2025"),
         ("贵州茅台2024年营业收入是多少", "贵州茅台", "2024"),
         ("贵州茅台2023年营业收入是多少", "贵州茅台", "2023"),
         ("宁德时代2025年营业收入是多少", "宁德时代", "2025")]


def main():
    with httpx.Client(base_url="http://127.0.0.1:8765", trust_env=False, timeout=145) as client:
        health = client.get("/api/health").json()

        def request(i):
            question, company, year = CASES[i % len(CASES)]
            started = perf_counter()
            response = client.post("/api/ask", json={"question": question})
            body = response.json()
            correct_scope = (response.status_code == 200 and body["status"] == "answered" and bool(body["citations"])
                             and all(c["company"] == company and c["period"] == year for c in body["citations"]))
            return {"request": i, "question": question, "http_status": response.status_code, "scope_ok": correct_scope,
                    "wall_ms": round((perf_counter() - started) * 1000, 1), "response": body}

        with ThreadPoolExecutor(2) as executor:
            list(executor.map(request, [0, 1]))  # 模型/检索热身不计入并发统计。
        started = perf_counter()
        with ThreadPoolExecutor(8) as executor:
            rows = list(executor.map(request, range(8)))
        seconds = perf_counter() - started
    report = {"provenance": snapshot(), "backend": health, "concurrency": 8, "requests": len(rows),
              "seconds": seconds, "completed_qps": len(rows) / seconds,
              "answered": sum(r["scope_ok"] for r in rows),
              "capacity_rejections": sum(r["http_status"] == 429 for r in rows),
              "p50_ms": statistics.median(r["wall_ms"] for r in rows), "rows": rows,
              "scope": "Source company/period checks, not independent semantic grading or sustained throughput."}
    Path("reports/agent-pool-live.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"rows", "backend", "provenance"}}, ensure_ascii=False))
    assert all(r["scope_ok"] or r["http_status"] == 429 for r in rows)
    assert len({r["response"]["trace_id"] for r in rows}) == len(rows)


if __name__ == "__main__":
    main()
