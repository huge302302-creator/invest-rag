"""S3默认关闭联网时，对照S2所有本地质量输出，仅允许新增来源字段的兼容默认值。"""

import argparse
import json
import subprocess
import sys

from check_migration import canonical

from invest_rag.core.config import ROOT


def compatible(value):
    if isinstance(value, dict):
        result = {k: compatible(v) for k, v in value.items()}
        if result.get("source_type") == "report" and result.get("fetched_at") is None:
            result.pop("source_type", None)
            result.pop("fetched_at", None)
        if ("embedding_model" in result and "index" in result and result.get("web") == {
                "enabled": False, "provider": "cninfo_annual_report_title_search", "threshold_margin": 0.05}):
            result.pop("web")
        return result
    if isinstance(value, list):
        return [compatible(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="db93c4d")
    args = parser.parse_args()
    checks = []
    reports = {name: name for name in ["evaluation.json", "experiments.json", "answers.json", "e6_guardrails.json", "e8_router.json", "e9_memory.json"]}
    reports["blind_s2.json"] = "blind_s3.json"
    for name, current in reports.items():
        old = subprocess.run(["git", "show", f"{args.baseline}:reports/{name}"], cwd=ROOT,
                             capture_output=True, encoding="utf-8", check=True)
        before = compatible(canonical(json.loads(old.stdout)))
        after = compatible(canonical(json.loads((ROOT / "reports" / current).read_text(encoding="utf-8"))))
        checks.append({"baseline_report": name, "current_report": current, "identical": before == after})
    report = {"baseline_commit": args.baseline, "status": "passed" if all(c["identical"] for c in checks) else "failed",
              "scope": "默认关闭联网，E1–E6、E8–E9及CFQA完整答案引用与S2相等，去除观测量及新增字段report/null默认值",
              "allowed_additions": ["source_type=report与fetched_at=null兼容默认值", "health的web关闭能力说明，启用或其他配置值不豁免"],
              "checks": checks}
    (ROOT / "reports/s3-regressions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
