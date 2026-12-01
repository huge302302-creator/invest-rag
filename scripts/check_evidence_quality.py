"""固定开发题的补充证据检查；不以状态命中率替代数值与口径核对。"""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT

WULIANGYE_REPORT = "https://static.cninfo.com.cn/finalpage/2023-04-29/1216689063.PDF"
# 来自同一份公开年报：p53审计事项用万元表述，p12营业收入构成表用元表述。
REVENUE_VARIANTS = [(53, "7,396,864.07", "万元"), (12, "73,968,640,704.54", "单位：元")]


def revenue_supported(row):
    if row["response"]["status"] != "answered":
        return False
    for chunk in row["response"]["citations"]:
        quote = re.sub(r"\s+", "", chunk["excerpt"])
        if (chunk["company"] == "五粮液" and chunk["period"] == "2022"
                and chunk["source_url"] == WULIANGYE_REPORT and "营业收入" in quote
                and any(chunk["page"] == page and amount in quote and unit in quote
                        for page, amount, unit in REVENUE_VARIANTS)):
            return True
    return False


def check_calculation_spans(rows):
    checks = []
    for row in rows:
        response = row["response"]
        if response["status"] != "answered":
            continue
        sources = {s["citation"]: s for s in response["citations"]}
        parents = {h["chunk"]["id"]: h["chunk"] for tool in response["trace"].get("tools", [])
                   for h in tool.get("evidence_snapshot", [])}
        for calculation in response["trace"].get("calculations", []):
            for side in ["left", "right"]:
                number = calculation[side]
                source = sources.get(number["source"])
                valid = False
                chunk = parents.get(source["chunk_id"]) if source else None
                if source and chunk:
                    parent = chunk["parent_text"] or chunk["text"]
                    start = parent.find(source["excerpt"])
                    valid = (start >= 0 and start <= number["start"] < number["end"] <= start + len(source["excerpt"])
                             and parent[number["start"]:number["end"]] == number["literal"])
                checks.append({"case": row["id"], "side": side, "source": number["source"], "passed": valid})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/e12-evidence-quality.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    raw = args.report.read_bytes()
    data = json.loads(raw)
    rows = data["multi_cases"]
    m02 = next(r for r in rows if r["id"] == "M02")
    spans = check_calculation_spans(rows)
    checks = {"m02_reported_revenue_and_unit": revenue_supported(m02),
              "calculation_operands_in_final_quotes": bool(spans) and all(c["passed"] for c in spans)}
    result = {"created_at": datetime.now(timezone.utc).isoformat(),
              "status": "passed" if all(checks.values()) else "failed", "checks": checks,
              "evaluation_report": args.report.name, "evaluation_sha256": hashlib.sha256(raw).hexdigest(),
              "m02_reference": {"source_url": WULIANGYE_REPORT, "variants": REVENUE_VARIANTS},
              "strict_m02_reference_supported": revenue_supported(next(r for r in data["strict_cases"] if r["id"] == "M02")),
              "calculation_spans": spans,
              "limitations": "仅验证指定开发题的已知收入表述和计算引用范围；未覆盖全部财务语义，也未代替人工抽检。"}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
