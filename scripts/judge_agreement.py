"""计算 LLM-as-Judge 与人工评分的 Cohen's kappa；须先有 judge-ratings.json 与已填写的人工 ratings.csv。

人工评分未填写时如实报告 n=0 / kappa=None，不伪造一致率。
"""

import argparse
import csv
import json
from pathlib import Path

from invest_rag.observability.judge import DIMENSIONS, cohens_kappa


def interpret(kappa):
    if kappa is None:
        return "无法计算（样本不足或两方无变异）"
    if kappa > 0.61:
        return "实质性一致，可自动化信任"
    if kappa >= 0.40:
        return "中等一致，需人工复核分歧"
    return "一致性弱，rubric 或 judge 需修订"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("reports/human-review-current"))
    args = parser.parse_args()
    judge = json.loads((args.directory / "judge-ratings.json").read_text(encoding="utf-8"))
    judge_by_id = {r["review_id"]: r for r in judge["rows"]}
    with (args.directory / "ratings.csv").open(encoding="utf-8-sig", newline="") as stream:
        human_rows = list(csv.DictReader(stream))

    report = {"status": "agreement_computed", "not_human_correctness": True,
              "judge_model": judge.get("judge_model"), "self_preference_risk": judge.get("self_preference_risk"),
              "dimensions": {}}
    for dim in DIMENSIONS:
        pairs, na_dropped, missing = [], 0, 0
        for row in human_rows:
            rid = row["review_id"]
            human = (row.get(dim) or "").strip().upper()
            machine = judge_by_id.get(rid, {}).get(dim)
            if machine is None or not human:
                missing += 1
                continue
            if human == "NA" or machine == "NA":
                na_dropped += 1
                continue
            pairs.append((machine, human))
        kappa = cohens_kappa(pairs)
        report["dimensions"][dim] = {"n": len(pairs), "kappa": kappa, "interpretation": interpret(kappa),
                                     "na_dropped": na_dropped, "missing": missing}
    (args.directory / "judge-agreement.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
