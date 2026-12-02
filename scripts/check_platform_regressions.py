"""新架构不退化检查：真实本地复跑、公开留出、MCP、CRAG和记忆分别验收。"""

import ast
import json
import subprocess

from check_agent_regressions import normalize
from check_evidence_quality import check_calculation_spans, revenue_supported
from check_table_context import case_supported, context_links, validate_link

from invest_rag.core.config import ROOT

BASELINE = "3b43b55"


def original(path):
    return subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT)


def ask_ast(raw):
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "RAGService")
    return ast.dump(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "ask"))


def main():
    names = ["evaluation.json", "experiments.json", "answers.json", "e6_guardrails.json", "e8_router.json", "e9_memory.json"]
    mapping = {name: name for name in names}
    mapping["blind_s5.json"] = "blind_platform.json"
    checks = []
    for before, after in mapping.items():
        old = normalize(json.loads(original("reports/" + before)))
        new = normalize(json.loads((ROOT / "reports" / after).read_bytes()))
        checks.append({"baseline_report": before, "current_report": after, "passed": old == new})
    protected = ["src/invest_rag/guardrails", "src/invest_rag/retrieval/router.py", "src/invest_rag/generation/gate.py",
                 "src/invest_rag/memory/session.py", "src/invest_rag/memory/budget.py", "src/invest_rag/memory/compact.py",
                 "src/invest_rag/memory/__init__.py", "src/invest_rag/interfaces/schemas.py", "web/app.js"]
    changed = subprocess.check_output(["git", "diff", "--name-only", BASELINE, "--", *protected], cwd=ROOT, text=True).splitlines()
    checks.append({"protected_legacy_sources": protected, "passed": not changed, "changed": changed})
    pipeline = ROOT / "src/invest_rag/core/pipeline.py"
    checks.append({"ask_signature_and_body_unchanged": True, "passed": ask_ast(original(pipeline.relative_to(ROOT).as_posix())) == ask_ast(pipeline.read_bytes())})
    for name in ["mcp-crag-verified.json", "layered-memory.json", "e13_corrective_verified.json"]:
        report = json.loads((ROOT / "reports" / name).read_bytes())
        checks.append({"integration_report": name, "passed": all(report["checks"].values())})
    corrective = json.loads((ROOT / "reports/e13_corrective_verified.json").read_bytes())
    rows = {r["id"]: r for r in corrective["cases"]}
    spans = check_calculation_spans(corrective["cases"])
    table_case = json.loads((ROOT / "data/eval/table_context.jsonl").read_text(encoding="utf-8").splitlines()[1])
    links = [validate_link(r, link) for r in corrective["cases"] for link in context_links(r)]
    checks += [{"known_wuliangye_revenue_and_unit": True, "passed": revenue_supported(rows["C03"])},
               {"known_catl_unit_and_year_header": True, "passed": case_supported(table_case, rows["C04"])},
               {"calculation_literals_in_final_quotes": True, "passed": bool(spans) and all(c["passed"] for c in spans)},
               {"all_corrective_context_links_replayable": True, "passed": bool(links) and all(links)}]
    memory = json.loads((ROOT / "reports/layered-memory.json").read_bytes())
    live_path = ROOT / "reports/layered-memory-live.json"
    live = json.loads(live_path.read_bytes()) if live_path.exists() else None
    result = {"baseline_commit": BASELINE, "automatic_status": "passed" if all(c["passed"] for c in checks) else "failed",
              "scope": "E1–E6/E8/E9及CFQA实际复跑逐字段比较；旧会话源与ask保持不变，新分层/Redis模块由用户新需求授权加入",
              "checks": checks, "redis_protocol_engine": memory["engine"],
              "live_redis_verified": bool(live and live.get("live_redis_verified") and all(live["checks"].values())),
              "manual_correctness": None,
              "limits": ["真实Redis服务尚需单独运行验收；协议模拟结果单列", "CRAG使用LLM三态评价，未训练原论文评价器",
                         "E10–E12沿用已冻结完整实测，本轮另测E13，不将旧记录说成本轮复跑"]}
    output = ROOT / "reports/platform-regressions.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["automatic_status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
