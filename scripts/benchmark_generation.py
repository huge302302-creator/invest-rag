"""少量同题热请求对比；验证答案与调用次数，不用单次请求推断生产吞吐。"""

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

CASES = [
    ("revenue", "贵州茅台2024年营业收入是多少？", ["170,899,152,276.34"]),
    ("chairman", "科大讯飞2025年的董事长是谁？", ["刘庆峰", "董事长"]),
    ("comparison", "对比贵州茅台2024年和2023年的营业收入", ["170,899,152,276.34", "147,693,604,994.14"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, choices=["baseline", "combined"])
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    results = []
    with httpx.Client(base_url="http://127.0.0.1:8765", trust_env=False, timeout=145) as client:
        for iteration in range(args.rounds + 1):
            for case, question, expected in CASES:
                started = time.perf_counter()
                response = client.post("/api/ask", json={"question": question})
                response.raise_for_status()
                answer = response.json()
                calls = answer["trace"].get("agent", {}).get("budget", {}).get("llm_calls", [])
                success = (answer["status"] == "answered" and answer["mode"] == "llm_narrative"
                           and all(value in answer["answer"] for value in expected) and bool(answer["citations"]))
                item = {"case": case, "warmup": iteration == 0, "correct": success,
                        "http_ms": round((time.perf_counter() - started) * 1000, 1),
                        "handler_ms": answer["trace"]["latency_ms"], "llm_calls": len(calls), "response": answer}
                results.append(item)
                print(json.dumps({k: v for k, v in item.items() if k != "response"}, ensure_ascii=False), flush=True)
    measured = [r for r in results if not r["warmup"]]
    output = {"label": args.label, "rounds": args.rounds, "sample_count": len(measured),
              "correct": sum(r["correct"] for r in measured),
              "median_ms": statistics.median(r["handler_ms"] for r in measured),
              "mean_ms": statistics.mean(r["handler_ms"] for r in measured), "requests": results}
    destination = Path(__file__).resolve().parents[1] / f"reports/generation-{args.label}.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "requests"}, ensure_ascii=False), flush=True)
    assert output["correct"] == len(measured), "回答质量回归，详见报告"
    assert all(r["llm_calls"] == (2 if args.label == "baseline" else 1) for r in measured)


if __name__ == "__main__":
    main()
