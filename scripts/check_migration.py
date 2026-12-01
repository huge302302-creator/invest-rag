"""S2逐字段比较所有评测与答案，仅忽略观测时间和随机请求标识。"""

import argparse
import ast
import difflib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from invest_rag.core.config import ROOT


def canonical(value):
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()
                if key not in {"created_at", "run_at", "started_at", "trace_id", "session_id", "ms"}
                and not key.endswith("_ms")}
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="a80200e")
    parser.add_argument("--blind-report", type=Path, default=ROOT / "reports/blind_s2.json")
    args = parser.parse_args()
    reports = {name: ROOT / "reports" / name for name in [
        "evaluation.json", "experiments.json", "answers.json", "e6_guardrails.json", "e7_rerank.json",
        "e8_router.json", "e9_memory.json"]}
    reports["blind_v1.json"] = args.blind_report
    checks = []
    for name, path in reports.items():
        previous = subprocess.run(["git", "show", f"{args.baseline}:reports/{name}"], cwd=ROOT,
                                  capture_output=True, encoding="utf-8", check=True)
        before = canonical(json.loads(previous.stdout))
        after = canonical(json.loads(path.read_text(encoding="utf-8")))
        expected = json.dumps(before, ensure_ascii=False, sort_keys=True, indent=2)
        actual = json.dumps(after, ensure_ascii=False, sort_keys=True, indent=2)
        check = {"baseline_report": name, "current_report": str(path.relative_to(ROOT)),
                 "identical": before == after,
                 "expected_sha256": hashlib.sha256(expected.encode()).hexdigest(),
                 "actual_sha256": hashlib.sha256(actual.encode()).hexdigest()}
        if before != after:
            check["difference"] = list(difflib.unified_diff(expected.splitlines(), actual.splitlines()))[:60]
        checks.append(check)
    protected = ["src/invest_rag/guardrails", "src/invest_rag/memory", "src/invest_rag/retrieval/router.py",
                 "src/invest_rag/generation/gate.py", "src/invest_rag/interfaces/schemas.py", "web/app.js"]
    protected += [str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "scripts").glob("evaluate*.py")]
    changed = subprocess.run(["git", "diff", "--name-only", args.baseline, "--", *protected], cwd=ROOT,
                             capture_output=True, encoding="utf-8", check=True).stdout.splitlines()
    checks.append({"protected_sources": protected, "identical": not changed, "changed": changed})
    old_pipeline = subprocess.run(["git", "show", f"{args.baseline}:src/invest_rag/core/pipeline.py"], cwd=ROOT,
                                  capture_output=True, encoding="utf-8", check=True).stdout

    def ask_ast(source):
        tree = ast.parse(source)
        service = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RAGService")
        return ast.dump(next(node for node in service.body if isinstance(node, ast.FunctionDef) and node.name == "ask"))

    same_ask = ask_ast(old_pipeline) == ask_ast((ROOT / "src/invest_rag/core/pipeline.py").read_text(encoding="utf-8"))
    checks.append({"method": "RAGService.ask signature and body AST", "identical": same_ask})
    report = {"baseline_commit": args.baseline, "status": "passed" if all(r["identical"] for r in checks) else "failed",
              "scope": "E1–E9及CFQA完整回答、引用与trace步骤逐字段相等，仅去除观测时间与随机请求标识", "checks": checks}
    (ROOT / "reports/s2-equivalence.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
