"""检查S5的三次连续提交实测前置条件，不以重复携带同一份报告充数。"""

import hashlib
import json
import subprocess
import sys

from invest_rag.core.config import ROOT


def git_read(commit, path):
    result = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=False)
    return result.stdout if result.returncode == 0 else None


def main():
    commits = subprocess.run(["git", "log", "-3", "--format=%H"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.splitlines()
    rows, timestamps = [], set()
    for commit in commits:
        raw = git_read(commit, "reports/e11_agent_loop.json")
        manifest_raw = git_read(commit, "reports/s4-code-manifest.json")
        reasons = []
        if raw is None or manifest_raw is None:
            reasons.append("missing_real_e11_or_code_manifest")
        else:
            report, manifest = json.loads(raw), json.loads(manifest_raw)
            if report.get("status") != "passed" or report.get("selection_validation_failure_rate") != 0:
                reasons.append("e11_not_passed_with_zero_failures")
            if not report.get("checks") or not all(report["checks"].values()):
                reasons.append("e11_checks_not_all_passed")
            if report.get("created_at") in timestamps:
                reasons.append("same_evaluation_reused")
            timestamps.add(report.get("created_at"))
            if manifest.get("evaluation_report_sha256") != hashlib.sha256(raw).hexdigest():
                reasons.append("report_fingerprint_mismatch")
            for path, expected in manifest["sha256"].items():
                content = git_read(commit, path)
                if content is None or hashlib.sha256(content).hexdigest() != expected:
                    reasons.append("source_fingerprint_mismatch:" + path)
                    break
        rows.append({"commit": commit, "valid": not reasons, "reasons": reasons})
    ready = len(rows) == 3 and all(r["valid"] for r in rows)
    print(json.dumps({"s5_ready": ready, "required_consecutive_commits": 3,
                      "valid_records_in_latest_three": sum(r["valid"] for r in rows), "checks": rows},
                     ensure_ascii=False, indent=2))
    if not ready:
        raise SystemExit(2)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
