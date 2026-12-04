"""Capture public API outputs for the frozen black-box suite."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx

from invest_rag.observability.provenance import snapshot

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data/eval/framework-blackbox.jsonl"


def collect(url, output):
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    with httpx.Client(base_url=url, trust_env=False, timeout=150) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "url": url, "provenance": snapshot(),
                  "dataset_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
                  "backend": health.json()["backend"], "rows": []}
        # A window beyond the last match must also have an empty summary.
        probe = {"question": "贵州茅台2024年茅台酒产品的毛利率是多少？", "offset": 10000, "limit": 1}
        report["pagination_probe"] = {"input": probe}
        for endpoint in ("search", "search/summary"):
            response = client.post(f"/api/{endpoint}", json=probe)
            report["pagination_probe"][endpoint] = {"http_status": response.status_code,
                                                    "body": response.json()}
        for case in cases:
            row = {**case}
            payload = {"question": case["question"], **case["filters"]}
            for endpoint in ("search", "ask"):
                started = perf_counter()
                try:
                    response = client.post(f"/api/{endpoint}", json={**payload, "limit": 3}
                                           if endpoint == "search" else payload)
                    target = {"http_status": response.status_code}
                    response.raise_for_status()
                    body = response.json()
                    if endpoint == "search":
                        target["results"] = body["results"]
                    else:
                        target.update({k: body[k] for k in ("status", "mode", "answer", "citations",
                                                             "gate_reason", "trace_id")})
                except (httpx.HTTPError, KeyError, ValueError) as exc:
                    target = {"error": type(exc).__name__, "detail": str(exc)}
                row[endpoint] = {**target, "seconds": round(perf_counter() - started, 3)}
            report["rows"].append(row)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(case["id"], row["ask"].get("status", row["ask"].get("error")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/framework-blackbox-http.json")
    args = parser.parse_args()
    collect(args.url, args.output)

