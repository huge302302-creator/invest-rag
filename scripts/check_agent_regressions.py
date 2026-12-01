"""S4关闭反馈环时与S3逐题比较，允许模型配置可用性观测发生变化。"""

import ast
import json
import subprocess
import sys

from check_migration import canonical
from check_web_regressions import compatible

from invest_rag.core.config import ROOT


def normalize(value):
    value = compatible(canonical(value))
    if isinstance(value, dict):
        if "embedding_model" in value and "index" in value:
            value = {k: v for k, v in value.items() if k not in {"llm_configured", "llm_enabled"}}
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


def git_file(path):
    return subprocess.run(["git", "show", f"48503ba:{path}"], cwd=ROOT, capture_output=True,
                          encoding="utf-8", check=True).stdout


def main():
    reports = {name: name for name in ["evaluation.json", "experiments.json", "answers.json", "e6_guardrails.json", "e8_router.json", "e9_memory.json"]}
    reports["blind_s3.json"] = "blind_s4.json"
    checks = []
    for before_name, after_name in reports.items():
        before = normalize(json.loads(git_file("reports/" + before_name)))
        after = normalize(json.loads((ROOT / "reports" / after_name).read_text(encoding="utf-8")))
        checks.append({"before": before_name, "after": after_name, "identical": before == after})
    protected = ["src/invest_rag/guardrails", "src/invest_rag/retrieval/router.py",
                 "src/invest_rag/generation/gate.py", "src/invest_rag/memory", "src/invest_rag/interfaces/schemas.py", "web/app.js"]
    changed = subprocess.run(["git", "diff", "--name-only", "48503ba", "--", *protected], cwd=ROOT,
                             capture_output=True, encoding="utf-8", check=True).stdout.splitlines()
    checks.append({"protected_modules": protected, "identical": not changed, "changed": changed})

    def ask_ast(source):
        service = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "RAGService")
        return ast.dump(next(n for n in service.body if isinstance(n, ast.FunctionDef) and n.name == "ask"))

    checks.append({"method": "RAGService.ask signature and body AST",
                   "identical": ask_ast(git_file("src/invest_rag/core/pipeline.py")) == ask_ast(
                       (ROOT / "src/invest_rag/core/pipeline.py").read_text(encoding="utf-8"))})
    report = {"baseline_commit": "48503ba", "status": "passed" if all(c["identical"] for c in checks) else "failed",
              "scope": "关闭Agent时E1–E6、E8–E9和CFQA完整回答、来源、步骤不变，仅忽略观测量、新增默认来源字段及health的LLM配置布尔值",
              "checks": checks}
    (ROOT / "reports/s4-regressions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
