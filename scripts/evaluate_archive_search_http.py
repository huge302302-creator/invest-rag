"""Measure the public search endpoint on every existing archive holdout case."""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from statistics import mean

import httpx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/eval/archive-chunking.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/framework-search-holdout.json")
    args = parser.parse_args()
    cases = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    rows = []
    with httpx.Client(base_url=args.url, timeout=30, trust_env=False) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        index = health.json()["backend"]["index"]
        for case in cases:
            if case["split"] != "holdout":
                continue
            row = {k: case[k] for k in ("id", "company", "period", "metric", "question")}
            gold = case["gold"]
            values = {Decimal(g["number"].replace(",", "")) for g in gold}
            row.update(gold_pages=sorted({g["page"] for g in gold}), page_hit=False, excerpt_hit=False,
                       number_any_page=False)
            try:
                response = client.post("/api/search", json={**{k: row[k] for k in ("company", "period", "question")},
                                                            "limit": 3})
                response.raise_for_status()
                results = response.json()["results"]
                row["pages"] = [c["page"] for c in results]
                row["scope_ok"] = all(c["company"] == row["company"] and c["period"] == row["period"]
                                      for c in results)
                for c in results:
                    if c["source_url"] == case["source_url"]:
                        tokens = re.findall(r"(?<![\d.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d.])",
                                            c["excerpt"])
                        if any(Decimal(t.replace(",", "")) in values for t in tokens):
                            row["number_any_page"] = True
                    if c["source_url"] != case["source_url"] or c["page"] not in row["gold_pages"]:
                        continue
                    row["page_hit"] = True
                    compact = re.sub(r"\s+", "", c["excerpt"])
                    if any(g["page"] == c["page"] and re.sub(r"\s+", "", g["quote"]) in compact for g in gold):
                        row["excerpt_hit"] = True
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                row["error"] = type(exc).__name__
            rows.append(row)
    def aggregate(group):
        return {"n": len(group), "number_any_page_at_3": mean(r["number_any_page"] for r in group),
                "page_hit_at_3": mean(r["page_hit"] for r in group),
                "source_span_hit_at_3": mean(r["excerpt_hit"] for r in group)}
    output = {"dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "created_at": datetime.now(timezone.utc).isoformat(),
              "url": args.url, "index_fingerprint": index["corpus_fingerprint"], "scope": "archive search, explicit filters",
              "documents": len({(r["company"], r["period"]) for r in rows}), "errors": sum("error" in r for r in rows),
              "scope_errors": sum(r.get("scope_ok") is False for r in rows), **aggregate(rows),
              "by_metric": {m: aggregate([r for r in rows if r["metric"] == m]) for m in sorted({r["metric"] for r in rows})},
              "rows": rows}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in output.items() if k not in ("rows", "by_metric")})


if __name__ == "__main__":
    main()

