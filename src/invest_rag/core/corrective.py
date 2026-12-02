"""保留Planner的CRAG适配模式；三态检索评价、纠正和最终反思分别留痕。"""

from invest_rag.core.multi_agent import MultiToolWorkflow
from invest_rag.generation.corrective import CorrectivePlanner
from invest_rag.tools.corrective import CorrectiveToolRegistry


class CorrectiveWorkflow(MultiToolWorkflow):
    registry: CorrectiveToolRegistry

    def __init__(self, service, model=None, registry=None):
        planner = model or CorrectivePlanner()
        tools = registry or CorrectiveToolRegistry(service, planner, getattr(service, "tool_notify", None))
        super().__init__(service, planner, tools)

    def prepare(self, state):
        self.model.grades.clear()
        self.registry.web_attempts.clear()
        self.registry.assessments.clear()
        output = super().prepare(state)
        state["trace"].set(agent_mode="crag")
        return output

    def sufficient(self, state):
        if not super().sufficient(state):
            return False
        correct_pairs = {(h.chunk.company, h.chunk.period) for h in state["hits"]
                         if h.chunk.source_type != "quote" and self.model.grades.get(h.chunk.id) == "correct"}
        return self.required_pairs(state["question"], state["effective"]) <= correct_pairs

    def tool_execution(self, state):
        output = super().tool_execution(state)
        if output.get("result") is not None:
            return output
        record = state["tool_calls"][-1]
        if (record["tool"] == "web_search" and record["status"] == "ok"
                and record.get("retrieval_quality", {}).get("grade") in {"incorrect", "ambiguous"}):
            pair = (state["arguments"].company, state["arguments"].period)
            correct_pairs = {(h.chunk.company, h.chunk.period) for h in state["hits"]
                             if self.model.grades.get(h.chunk.id) == "correct"}
            if pair not in correct_pairs:
                state["trace"].set(gate_reason="corrective_evidence_exhausted")
                return {**output, "result": self.refused(state, "纠正检索后仍无已确认的证据，暂不能回答。", "insufficient_evidence")}
        return output

    def reflection(self, state):
        correct_pairs = {(s["chunk"]["company"], s["chunk"]["period"]) for s in state["result"].sources
                         if self.model.grades.get(s["chunk"]["id"]) == "correct"}
        if not self.required_pairs(state["question"], state["effective"]) <= correct_pairs:
            state["trace"].set(gate_reason="corrective_sources_incomplete")
            return {"result": self.refused(state, "最终引用缺少已通过检索评价的来源，暂不能回答。", "insufficient_evidence")}
        return super().reflection(state)

    def finish(self, state):
        active = bool(state.get("tool_calls"))
        state["trace"].set(corrective={"assessments": list(self.registry.assessments) if active else [],
                                     "web_attempts": len(self.registry.web_attempts) if active else 0, "web_limit_per_company_year": 1,
                                     "evaluator": "LLM three-way grader; financial CRAG adaptation"})
        return super().finish(state)
