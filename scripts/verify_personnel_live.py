"""人员问答的实机回归：用原始失败问题校验状态、引用与模型回答。"""

import json
from pathlib import Path

import httpx


def main():
    output = []
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=145, trust_env=False) as client:
        for question in ["科大讯飞的董事长是谁", "2025年科大讯飞的董事长是谁", "2025年中国平安的董事长是谁"]:
            response = client.post("/api/ask", json={"question": question})
            response.raise_for_status()
            result = response.json()
            output.append(result)
            print(json.dumps({"question": question, "status": result["status"], "mode": result["mode"],
                              "answer": result["answer"], "gate_reason": result["gate_reason"],
                              "web": result["trace"].get("web"),
                              "citations": [{k: c[k] for k in ["company", "period", "page", "excerpt"]}
                                            for c in result["citations"]]}, ensure_ascii=False, indent=2), flush=True)
    destination = Path(__file__).resolve().parents[1] / "reports/personnel-live.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    assert output[0]["status"] == "insufficient_evidence"
    assert output[0]["gate_reason"] == "report_period_required"
    assert output[1]["status"] == "answered" and output[1]["mode"] == "llm_narrative"
    assert "刘庆峰" in output[1]["answer"] and "董事长" in output[1]["answer"]
    assert any("刘庆峰" in c["excerpt"] and c["company"] == "科大讯飞" and c["period"] == "2025"
               for c in output[1]["citations"])
    assert output[2]["status"] in {"answered", "insufficient_evidence"}, output[2]["status"]


if __name__ == "__main__":
    main()
