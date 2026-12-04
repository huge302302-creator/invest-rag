"""真实模型验收：搜索概览与证据问答均须产生带引用的语言整理。"""

import json
import time
from pathlib import Path

import httpx


def main():
    question = "贵州茅台2024年营业收入是多少？"
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=150, trust_env=False) as client:
        started = time.perf_counter()
        search_response = client.post("/api/search", json={"question": question})
        search_response.raise_for_status()
        search = search_response.json()
        assert search["results"]
        search_ms = round((time.perf_counter() - started) * 1000, 1)
        summary_response = client.post("/api/search/summary", json={"question": question})
        summary_response.raise_for_status()
        summary = summary_response.json()
        answer_response = client.post("/api/ask", json={"question": question})
        answer_response.raise_for_status()
        answer = answer_response.json()
        output = {"question": question, "search_ms": search_ms, "search": search,
                  "summary": summary, "answer": answer}
        destination = Path(__file__).resolve().parents[1] / "reports/narrative-live.json"
        destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"search_ms": search_ms, "summary": summary, "answer_status": answer["status"],
                          "answer_mode": answer["mode"], "answer": answer["answer"],
                          "presentation": answer["trace"].get("presentation"),
                          "llm_calls": [{k: call.get(k) for k in ["purpose", "completed", "latency_ms", "error_type"]}
                                        for call in answer["trace"].get("agent", {}).get("budget", {}).get("llm_calls", [])]},
                         ensure_ascii=False, indent=2))
        assert summary["status"] == "ready", summary
        assert answer["status"] == "answered" and answer["mode"] == "llm_narrative"
        assert answer["citations"] and "[" in answer["answer"]


if __name__ == "__main__":
    main()
