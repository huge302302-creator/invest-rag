"""两条已核对公开年报的跨页证据断言；不是独立盲测或人工评分。"""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT


def context_links(row):
    return [link for step in row["response"]["trace"]["steps"] if step["step"] == "table_context" for link in step["links"]]


def validate_link(row, link):
    citations = {c["citation"]: c for c in row["response"]["citations"]}
    value, header = citations.get(link["value_citation"]), citations.get(link["context_citation"])
    if not value or not header or value["citation"] == header["citation"]:
        return False
    evidence = link["evidence"]
    chunk, quote = evidence["chunk"], evidence["excerpt"]
    parent = chunk["parent_text"] or chunk["text"]
    source_keys = ["company", "period", "source_url", "source_type", "doc_id"]
    if (any(value[k] != header[k] or header[k] != chunk[k] for k in source_keys)
            or evidence["citation"] != header["citation"] or chunk["id"] != header["chunk_id"]
            or chunk["page"] != header["page"] or quote != header["excerpt"]
            or not 0 <= chunk["start"] < chunk["end"] <= len(parent)
            or parent[chunk["start"]:chunk["end"]] != quote):
        return False
    if link["reason"] == "adjacent_statement_header":
        return header["page"] == value["page"] - 1
    if link["reason"] == "financial_statement_unit_declaration":
        return header["page"] <= value["page"]
    return link["reason"] == "same_page_table_header" and header["page"] == value["page"]


def case_supported(case, row):
    if row["response"]["status"] != "answered":
        return False
    citations = {c["citation"]: c for c in row["response"]["citations"]}
    for link in context_links(row):
        if not validate_link(row, link) or link["reason"] != case["reason"]:
            continue
        value, header = citations[link["value_citation"]], citations[link["context_citation"]]
        if (all(value[k] == case[k] for k in ["company", "period", "source_url"])
                and value["page"] == case["value_page"] and case["literal"] in value["excerpt"]
                and header["page"] == case["context_page"]
                and case["unit"] in re.sub(r"\s+", "", header["excerpt"])):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "reports/e12_agent_quality.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/table-context-validation.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output保留历史记录")
    raw = args.report.read_bytes()
    current, baseline = json.loads(raw), json.loads(args.baseline.read_bytes())
    dataset = ROOT / "data/eval/table_context.jsonl"
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    rows = []
    for case in cases:
        old = next(r for r in baseline["multi_cases"] if r["id"] == case["e12_id"])
        new = next(r for r in current["multi_cases"] if r["id"] == case["e12_id"])
        rows.append({**case, "baseline_supported": case_supported(case, old), "current_supported": case_supported(case, new)})
    links = [validate_link(row, link) for row in current["multi_cases"] for link in context_links(row)]
    checks = {"two_known_cross_page_cases_supported": all(row["current_supported"] for row in rows),
              "all_context_links_replayable": bool(links) and all(links),
              "e12_automatic_checks_passed": all(current["checks"].values())}
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if all(checks.values()) else "failed",
              "scope": "同一12题开发集中的两条金额/单位跨页断言；不计作独立题集或人工正确率",
              "checks": checks, "rows": rows, "context_links_checked": len(links),
              "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
              "report": args.report.name, "report_sha256": hashlib.sha256(raw).hexdigest(),
              "baseline": args.baseline.name, "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              "human_correctness": None}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
