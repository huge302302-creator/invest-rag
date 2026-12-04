"""生成当前源码/索引快照，并把历史报告与当前版本分开记录。"""

import json

from invest_rag.core.config import ROOT
from invest_rag.observability.provenance import snapshot
from invest_rag.retrieval.service import Retriever


def main():
    current = snapshot()
    reports = []
    for name in ["full-archive-evaluation.json", "generation-comparison.json", "framework-fixed-scores.json",
                 "agent-pool-live.json", "hardening-http.json"]:
        path = ROOT / "reports" / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        reports.append({"file": name, "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
                        "reported_algorithm": data.get("retrieval_algorithm"),
                        "status": "matches_current_source" if data.get("provenance", {}).get("source_sha256")
                        == current["source_sha256"] else "historical_not_revalidated_for_current_source"})
    review = ROOT / "reports/human-review-current/human-results.json"
    result = {"current": current, "retrieval_algorithm": Retriever.ALGORITHM_VERSION, "historical_reports": reports,
              "human_review": json.loads(review.read_text(encoding="utf-8"))["status"] if review.exists() else "pending",
              "independent_blind_accuracy": None}
    (ROOT / "reports/project-status.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "current"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
