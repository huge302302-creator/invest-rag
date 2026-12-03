"""向Planner注入缺参/错误类型，验证真实BGE、DeepSeek与CRAG中的补全和一次纠正。"""

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.budget import RequestBudget
from invest_rag.core.config import ROOT
from invest_rag.core.corrective import CorrectiveWorkflow
from invest_rag.generation.corrective import CorrectivePlanner
from invest_rag.interfaces.cli import load_service, runtime_settings
from invest_rag.observability.trace import Trace
from invest_rag.tools.registry import ToolRegistry


class FaultPlanner(CorrectivePlanner):
    def __init__(self, fault):
        super().__init__()
        self.fault = fault
        self.plans = 0

    def plan(self, question, filters, tools, history, *args):
        self.plans += 1
        if self.plans == 1 and self.fault == "missing_arguments":
            return {"tool": "report_search", "arguments": {}}
        if self.plans == 1 and self.fault == "wrong_type":
            return {"tool": "report_search", "arguments": {
                "question": question, "company": "贵州茅台", "period": 2024}}
        return super().plan(question, filters, tools, history, *args)


def run(service, fault, question):
    model = FaultPlanner(fault)
    workflow = CorrectiveWorkflow(service, model)
    try:
        state = {"question": question, "filters": None, "strategy": "hybrid", "fusion": "rrf",
                 "diversify": True, "use_gate": True, "enable_llm": True, "conversation": "", "trace": Trace(),
                 "budget": RequestBudget(service.settings), "result": None, "web_tries": 0, "model_events": []}
        result = workflow.graph.invoke(state, {"recursion_limit": 64})["result"]
        return {"fault": fault, "planner_attempts": model.plans, "result": result.to_dict()}
    finally:
        workflow.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/planner-arguments-live.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    settings = replace(runtime_settings(), agent_enabled=False, agent_mode="crag").agent_profile()
    service = load_service(settings)
    try:
        question = "贵州茅台2024年的营业收入是多少？"
        registry = ToolRegistry(service, None)
        try:
            action, values = registry.validate({"tool": "web_search", "arguments": {"search_query": "贵州茅台 董事长"}},
                {"question": question, "effective": {"company": ["贵州茅台"], "period": ["2024"]}, "tool_calls": []})
        finally:
            registry.close()
        rows = []
        for fault, query in [("missing_arguments", question), ("wrong_type", question), ("none", "贵州茅台的董事长是谁")]:
            row = run(service, fault, query)
            rows.append(row)
            print(json.dumps({"fault": fault, "status": row["result"]["status"], "planner_attempts": row["planner_attempts"]}), flush=True)
        missing, wrong_type, unscoped = rows
        checks = {"original_web_missing_fields_completed": values.company == "贵州茅台" and values.period == "2024" and values.question == question,
                  "unknown_web_search_words_unchanged": action.arguments["search_query"] == "贵州茅台 董事长",
                  "missing_arguments_answered_with_sources": missing["result"]["status"] == "answered" and bool(missing["result"]["sources"]),
                  "completion_audited": any(s["step"] == "planning_arguments_completed" for s in missing["result"]["trace"]["steps"]),
                  "wrong_type_repaired_by_real_planner": wrong_type["result"]["status"] == "answered" and wrong_type["planner_attempts"] == 2,
                  "correction_audited": any(s["step"] == "planning_retry" for s in wrong_type["result"]["trace"]["steps"]),
                  "invalid_attempt_not_executed": len(wrong_type["result"]["trace"]["tools"]) == 1,
                  "unscoped_question_clarified_without_model": unscoped["result"]["trace"]["gate_reason"] == "report_period_required" and unscoped["planner_attempts"] == 0}
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if all(checks.values()) else "failed",
                  "checks": checks, "cases": rows,
                  "scope": "首个错误动作由脚本明确注入；补全后使用真实BGE/DeepSeek/CRAG，纠正分支由真实Planner生成；web参数复现不发出网页请求。不当作独立金融准确率评测。"}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "checks": checks}, ensure_ascii=False))
        if not all(checks.values()):
            raise SystemExit(1)
    finally:
        service.close()


if __name__ == "__main__":
    main()
