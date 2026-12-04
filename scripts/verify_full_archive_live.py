"""显式实机验收：会调用现有 LLM 接口，核对新公司回答的原文数值和本地引用。"""

import argparse
import asyncio
import json
import re
from pathlib import Path
from time import perf_counter

import httpx

from invest_rag.core.config import ROOT
from invest_rag.data.online import utc_now


async def verify(url, output):
    cases = [json.loads(line) for line in (ROOT / "data/eval/archive-chunking.jsonl").read_text(encoding="utf-8").splitlines()]
    wanted = [("中兴通讯", "2024", "营业收入"), ("宁德时代", "2025", "营业收入"),
              ("恒瑞医药", "2025", "研发投入"), ("万华化学", "2024", "每股收益")]
    selected = [next(c for c in cases if (c["company"], c["period"], c["metric"]) == target) for target in wanted]
    rows = []
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=150) as client:
        response = await client.get("/api/health")
        response.raise_for_status()
        backend = response.json()["backend"]
        catalog = (await client.get("/api/corpus")).json()
        if backend["index"]["documents"] != 100 or not backend["llm_enabled"]:
            raise ValueError("完整索引或 LLM 尚未启用")
        for case in selected:
            question = case["question"].replace("研发投入金额", "研发投入")
            started = perf_counter()
            answer = await client.post("/api/ask", json={"question": question, "company": case["company"],
                                                        "period": case["period"]})
            answer.raise_for_status()
            value = answer.json()
            calls = value.get("trace", {}).get("agent", {}).get("budget", {}).get("llm_calls", [])
            references = {gold["number"] for gold in case["gold"]}
            def has_reference(text):
                numbers = re.findall(r"(?<![\d.])[-+]?\d+(?:\.\d+)?(?![\d.])", text.replace(",", ""))
                return any(n.replace(",", "") in numbers for n in references)

            matching = any(has_reference(c["excerpt"]) for c in value["citations"])
            scoped = all(c["company"] == case["company"] and c["period"] == case["period"]
                         and c["source_type"] == "report" for c in value["citations"])
            row = {"question": question, "status": value["status"], "mode": value["mode"],
                   "http_ms": (perf_counter() - started) * 1000, "trace_id": value["trace_id"],
                   "reference_number_present": matching, "answer_number_present": has_reference(value["answer"]),
                   "local_scoped_citations": scoped,
                   "citations": [{k: c[k] for k in ["company", "period", "page", "source_url", "excerpt"]}
                                 for c in value["citations"]],
                   "calls": [{k: c.get(k) for k in ["purpose", "completed", "usage", "served_model", "latency_ms", "error_type"]}
                             for c in calls]}
            row["passed"] = bool(value["status"] == "answered" and value["mode"] in {"llm_extractive", "llm_narrative"}
                                 and matching and row["answer_number_present"] and scoped
                                 and calls and all(c["completed"] for c in calls))
            rows.append(row)
            print(json.dumps({k: row[k] for k in ["question", "status", "mode", "http_ms", "passed"]}, ensure_ascii=False), flush=True)
            # 即使单题未通过，也保留完整证据，继续完成这组已授权的有限验收。
            result = {"created_at": utc_now(), "url": url, "index": backend["index"],
                      "answer_companies": len(catalog["answer_companies"]), "answer_periods": catalog["answer_periods"],
                      "questions": rows, "passed": all(r["passed"] for r in rows),
                      "limitations": "Four live source-number checks, not broad answer accuracy or concurrent LLM throughput."}
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        search = await client.post("/api/search", json={"question": "贵州茅台2025年营业收入"})
        search.raise_for_status()
        sessions = await client.get("/api/sessions")
        sessions.raise_for_status()
    return all(r["passed"] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/full-archive-live.json")
    args = parser.parse_args()
    if not asyncio.run(verify(args.url, args.output)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
