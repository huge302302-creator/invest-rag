"""S5固定来源、默认本地及严格反馈环验收，人工项单独保留。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from check_agent_regressions import normalize

from invest_rag.core.config import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-report", type=Path, default=ROOT / "reports/e11_s5_strict.json")
    args = parser.parse_args()
    reports = {name: name for name in ["evaluation.json", "experiments.json", "answers.json", "e6_guardrails.json", "e8_router.json", "e9_memory.json"]}
    reports.update({"blind_s4.json": "blind_s5.json", "e10_web.json": "e10_s5.json"})
    checks = []
    for before_name, after_name in reports.items():
        raw = subprocess.run(["git", "show", f"29bc446:reports/{before_name}"], cwd=ROOT,
                             capture_output=True, encoding="utf-8", check=True).stdout
        before = normalize(json.loads(raw))
        after = normalize(json.loads((ROOT / "reports" / after_name).read_text(encoding="utf-8")))
        checks.append({"baseline_report": before_name, "current_report": after_name, "passed": before == after})
    e11 = json.loads(args.strict_report.read_text(encoding="utf-8"))
    checks.append({"strict_e11": True, "passed": e11["status"] == "passed" and all(e11["checks"].values()),
                   "report": args.strict_report.name,
                   "selection_validation_failures": e11["selection_validation_failures"]})
    e12 = json.loads((ROOT / "reports/e12_agent.json").read_text(encoding="utf-8"))
    checks.append({"multi_e12_automatic": True, "passed": all(e12["checks"].values())})
    protected = ["src/invest_rag/guardrails", "src/invest_rag/retrieval/router.py", "src/invest_rag/generation/gate.py",
                 "src/invest_rag/memory", "src/invest_rag/interfaces/schemas.py", "web/app.js"]
    changed = subprocess.run(["git", "diff", "--name-only", "29bc446", "--", *protected], cwd=ROOT,
                             capture_output=True, encoding="utf-8", check=True).stdout.splitlines()
    checks.append({"protected_sources": protected, "passed": not changed, "changed": changed})
    result = {"baseline_commit": "29bc446", "automatic_status": "passed" if all(c["passed"] for c in checks) else "failed",
              "scope": "固定本地/E10来源条件逐字段对比；严格S4 E11与多工具E12真实运行检查；人工验收单列",
              "human_review_status": e12["human_review"]["status"], "checks": checks}
    (ROOT / "reports/s5-regressions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["automatic_status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
