"""预热后串行测量真实 HTTP /api/ask，包含序列化及客户端往返开销。"""

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

from invest_rag.core.config import ROOT


@contextmanager
def managed_api(reranker, startup_timeout=120):
    """仅管理本次创建的服务进程，退出时关闭，不触碰用户已有服务。"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = dict(os.environ, RAG_ENABLE_LLM="false", RAG_RERANKER_MODEL=reranker,
               HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    log_dir = ROOT / "tmp"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"benchmark-api-{port}.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "invest_rag.interfaces.api:app", "--host", "127.0.0.1",
             "--port", str(port), "--no-access-log"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + startup_timeout
            with httpx.Client(base_url=url, timeout=2, trust_env=False) as client:
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f"服务启动失败，日志位于 {log_path}")
                    try:
                        if client.get("/api/health").is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.2)
                else:
                    raise TimeoutError(f"服务未在 {startup_timeout} 秒内就绪，日志位于 {log_path}")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def payload(case):
    return {"question": case["question"], "strategy": "hybrid", **case.get("filters", {})}


def benchmark(client, cases, count=100, warmup=30):
    if not cases or count < 1 or warmup < 1:
        raise ValueError("需要非空题集，count 和 warmup 均须为正数")
    health_response = client.get("/api/health")
    health_response.raise_for_status()
    backend = health_response.json()["backend"]
    if backend["llm_enabled"]:
        raise ValueError("延迟基线要求本地摘录模式，请关闭 RAG_ENABLE_LLM")
    for i in range(warmup):
        response = client.post("/api/ask", json=payload(cases[i % len(cases)]))
        response.raise_for_status()
        if "status" not in response.json():
            raise ValueError("预热响应缺少业务状态")
        if (i + 1) % 10 == 0:
            print(f"warmup {i + 1}/{warmup}", flush=True)
    rows = []
    for i in range(count):
        case = cases[i % len(cases)]
        start = time.perf_counter()
        row = {"request": i + 1, "case_id": case["id"]}
        try:
            response = client.post("/api/ask", json=payload(case))
            row["http_status"] = response.status_code
            response.raise_for_status()
            data = response.json()
            if not {"answer", "citations", "strategy", "gate_reason", "trace_id"} <= data.keys():
                raise ValueError("响应缺少契约字段")
            row.update(status=data["status"], trace_id=data["trace_id"], strategy=data["strategy"],
                       gate_reason=data["gate_reason"], rerank=data.get("trace", {}).get("rerank", {}))
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            row["error"] = type(exc).__name__
        row["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"measured {i + 1}/{count}, last={row['latency_ms']:.1f}ms", flush=True)
    latency = [r["latency_ms"] for r in rows]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "completed",
        "measurement_scope": "串行 HTTP POST /api/ask，完整问答及 JSON 往返，预热不计入",
        "strategy": "hybrid", "mode": "local_extractive", "requests": count,
        "warmup_requests": warmup, "distinct_cases": len(cases),
        "cases_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "selection": "冻结 retrieval.jsonl 顺序循环，无会话标识，每次独立问题",
        "p50_ms": round(float(np.percentile(latency, 50)), 3),
        "p95_ms": round(float(np.percentile(latency, 95)), 3),
        "max_ms": max(latency), "failures": sum("error" in r for r in rows),
        "business_refusals": sum(r.get("status") not in {None, "answered"} for r in rows),
        "statuses": dict(Counter(r.get("status", "request_failed") for r in rows)),
        "rerank_failures": sum(str(r.get("rerank", {}).get("reason", "")).startswith("failed:") for r in rows),
        "rerank_applied": sum(r.get("rerank", {}).get("enabled", False) for r in rows),
        "percentile_method": "numpy.percentile 默认 linear，包含所有测量请求（包括失败）",
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "backend": backend, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="省略时启动并清理专属本机服务")
    parser.add_argument("--reranker", default="", help="专属服务的本地精排目录，默认关闭")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/p95.json")
    args = parser.parse_args()
    cases = [json.loads(line) for line in (ROOT / "data/eval/retrieval.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]

    def run(url):
        with httpx.Client(base_url=url, timeout=args.timeout, trust_env=False) as client:
            return benchmark(client, cases, args.count, args.warmup)

    if args.base_url:
        report = run(args.base_url)
    else:
        with managed_api(args.reranker) as url:
            report = run(url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"backend", "rows"}}, ensure_ascii=False, indent=2))
    if report["failures"] or report["business_refusals"] or report["rerank_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
