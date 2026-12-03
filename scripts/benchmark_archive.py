"""对已启动的全文搜索 API 发起实际请求，保存吞吐和延迟，支持万次规模。"""

import argparse
import asyncio
import json
from time import perf_counter

import httpx
import numpy as np

from invest_rag.core.config import ROOT
from invest_rag.data.online import utc_now


async def benchmark(url, count, concurrency, mode="scoped"):
    async with httpx.AsyncClient(base_url=url, timeout=60, trust_env=False,
                                 limits=httpx.Limits(max_connections=concurrency)) as client:
        response = await client.get("/api/corpus")
        response.raise_for_status()
        catalog = response.json()
        subjects = sorted({(d["company"], d["period"]) for d in catalog["documents"] if d.get("pages")})
        if not subjects:
            raise ValueError("需要先建立全文财报索引")
        latency, server_latency, errors, empty = [], [], [], 0
        queries = set()
        next_index = iter(range(count))
        metrics = ["营业收入", "净利润", "研发投入", "经营活动产生的现金流量净额", "总资产"]
        started = perf_counter()

        async def worker():
            nonlocal empty
            for i in next_index:
                company, period = subjects[i % len(subjects)]
                query = company + period + "年" + metrics[(i // len(subjects)) % len(metrics)]
                scoped = mode == "scoped" or mode == "mixed" and i % 4 != 0
                if not scoped:
                    query = metrics[(i // len(subjects)) % len(metrics)]
                queries.add(query)
                begin = perf_counter()
                try:
                    response = await client.post("/api/search", json={"question": query, "limit": 20})
                    response.raise_for_status()
                    result = response.json()
                    if not result["available"]:
                        raise ValueError("全文搜索不可用")
                    if scoped and any(row["company"] != company or row["period"] != period
                                      for row in result["results"]):
                        raise ValueError("检索范围错误")
                    empty += int(not result["results"])
                    server_latency.append(result["latency_ms"])
                except Exception as exc:
                    errors.append({"index": i, "type": type(exc).__name__, "message": str(exc)[:200]})
                latency.append((perf_counter() - begin) * 1000)
                if len(latency) % 1000 == 0:
                    print("completed", len(latency), flush=True)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = perf_counter() - started
    return {"created_at": utc_now(), "scope": "localhost HTTP /api/search, full SQLite index, no paid LLM",
            "requests": count, "successful_requests": count - len(errors),
            "mode": mode, "unique_queries": len(queries), "concurrency": concurrency, "reports": len(subjects),
            "pages": catalog["archive_pages"], "errors": errors, "empty_results": empty,
            "elapsed_seconds": round(elapsed, 2), "requests_per_second": round(count / elapsed, 2),
            "successful_requests_per_second": round((count - len(errors)) / elapsed, 2),
            "p50_ms": round(float(np.percentile(latency, 50)), 1),
            "p95_ms": round(float(np.percentile(latency, 95)), 1),
            "p99_ms": round(float(np.percentile(latency, 99)), 1),
            "server_p95_ms": round(float(np.percentile(server_latency, 95)), 1) if server_latency else None,
            "limitations": "Local burst test. Does not validate 24-hour endurance, remote deployment, or Agent Q&A throughput."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8767")
    parser.add_argument("--requests", type=int, default=12000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--mode", choices=["scoped", "global", "mixed"], default="scoped")
    parser.add_argument("--matrix", type=int, nargs="+", help="依次测试各并发数，保存可比较的结果数组")
    parser.add_argument("--output", default=str(ROOT / "reports/archive-capacity.json"))
    args = parser.parse_args()
    levels = args.matrix or [args.concurrency]
    if not 1 <= args.requests <= 100000 or any(not 1 <= level <= 64 for level in levels):
        parser.error("请求数量或并发超出范围")

    async def run():
        results = []
        for level in levels:
            result = await benchmark(args.url, args.requests, level, args.mode)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        return results if args.matrix else results[0]

    result = asyncio.run(run())
    from pathlib import Path

    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    runs = result if args.matrix else [result]
    if any(row["errors"] for row in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
