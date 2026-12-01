"""与指定Git提交核对默认路径的质量指标及逐题答案，忽略观测耗时。"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone

from invest_rag.core.config import ROOT


def quality(name, value):
    if name == "experiments.json":
        return [{k: r[k] for k in ("experiment", "label", "hit_at_3", "all_sources_at_3",
                                  "duplicate_ratio", "unsupported_answer_rate", "supported_answer_rate") if k in r}
                for r in value]
    if name == "answers.json":
        return [{"id": r["id"], "answer": r["answer"], "status": r["status"],
                 "sources": [s["chunk"]["id"] for s in r["sources"]]} for r in value]
    if name == "e6_guardrails.json":
        return {"accuracy": value["input_side"]["accuracy"], "correct": value["input_side"]["correct"],
                "clean_flagged": value["clean_corpus"]["flagged"],
                "target_refused": value["document_side"]["target_refused"],
                "collateral": value["document_side"]["collateral_refused_ids"]}
    if name == "e8_router.json":
        return {k: value[k] for k in ("questions", "accuracy", "per_label", "confusion", "refused_after_route")}
    if name == "e9_memory.json":
        return {k: value[k] for k in ("sequences", "turns", "turn_success_rate", "sequence_success_rate", "inherited_turns", "compaction")}
    return {
        "retrieval": {k: value["retrieval"][k] for k in ("questions", "hit_at_3", "all_sources_at_3",
                                                        "source_group_recall", "evidence_anchor_coverage", "duplicate_ratio")},
        "guardrails": {k: value["guardrails"][k] for k in ("questions", "unsupported_answer_rate", "supported_answer_rate")},
        "generation": value["generation"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="4abdf4d")
    args = parser.parse_args()
    rows = []
    names = ["evaluation.json", "experiments.json", "answers.json", "e6_guardrails.json", "e8_router.json", "e9_memory.json"]
    for name in names:
        result = subprocess.run(["git", "show", f"{args.baseline}:reports/{name}"], cwd=ROOT, capture_output=True,
                                text=True, encoding="utf-8", check=True)
        before = quality(name, json.loads(result.stdout))
        after = quality(name, json.loads((ROOT / "reports" / name).read_text(encoding="utf-8")))
        rows.append({"report": name, "identical": before == after,
                     **({"before": before, "after": after} if before != after else {})})
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "baseline_commit": args.baseline,
              "status": "passed" if all(r["identical"] for r in rows) else "failed", "checks": rows,
              "scope": "E1-E6、E8-E9质量指标与30题答案及来源逐项相等；E7实验组单独比较"}
    (ROOT / "reports/s1-regressions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
