"""strict 路径的一次模型选证据与成文，复用原有证据护栏和进程预算。"""

import re

from invest_rag.core.agent import AgentWorkflow
from invest_rag.core.budget import BudgetExceeded
from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer
from invest_rag.generation.context import excerpt
from invest_rag.generation.narrative import compose_evidence, numbers_of
from invest_rag.guardrails.faithfulness import sufficiency, validate_selections
from invest_rag.retrieval.financial import PATTERNS, best_financial_row, intent


def missing_financial_answer(question, selected, text):
    requested = intent(question)
    if not requested:
        return False
    pattern = PATTERNS[requested[0]]
    out_of_scope = 0
    values = set()
    for _, quote in selected:
        priority, position = best_financial_row(quote, requested, question)
        if priority:
            match = pattern.match(quote, position)
            if match:
                values.update(numbers_of(match["value"].replace("，", ",").replace("－", "-")))
        elif pattern.search(quote):
            out_of_scope += 1
    if out_of_scope == len(selected):
        return True
    # 有引文的“无法给出全年收入”仍然是拒答。正确作答后附带的口径限定保留。
    declined = re.search(r"(?:无法|不能)(?:从[^。；\n]{0,24}|据此|直接|据此直接)?"
                         r"(?:确认|确定|回答|得出|给出|提供)", text)
    return bool(declined and not values.intersection(numbers_of(text)))


class CombinedAgentWorkflow(AgentWorkflow):
    def agent_generation(self, state):
        question, hits, trace = state["question"], state["supported"], state["trace"]
        companies = sorted(set(self.service.retriever.companies) | {hit.chunk.company for hit in hits})
        event = {"purpose": "evidence_and_answer", "fallback": False}
        presentation = {"protocol": "combined", "status": "ready", "notice": ""}
        mode = "llm_narrative"
        try:
            selected, text = compose_evidence(question, hits, state["conversation"], state["budget"], self.model)
            if not selected:
                state["model_events"].append({**event, "no_evidence_selected": True})
                trace.set(gate_reason="model_no_evidence")
                return {"result": self.refused(state, "模型未选出支持问题的原文证据，已停止回答。", "insufficient_evidence")}
        except BudgetExceeded:
            raise
        except Exception as exc:
            # 不再调用第二次模型；只有通过原有检查的原文才能作为回退结果。
            selected = [(i, excerpt(question, hit, companies)) for i, hit in enumerate(hits, 1)]
            mode, text = "extractive", ""
            event.update(fallback=True, error_type=type(exc).__name__)
            presentation.update(status="fallback", notice="AI 整理未通过检查或暂不可用，已保留原文供核对。",
                                error_type=type(exc).__name__)
        trace.step("evidence_and_answer", mode=mode, status=presentation["status"])
        if missing_financial_answer(question, selected, text):
            state["model_events"].append(event)
            trace.set(gate_reason="financial_answer_missing")
            return {"result": self.refused(state, "所选引文未能回答所问财务口径。", "insufficient_evidence")}
        validate_selections({"evidence": [{"source": n, "quote": q} for n, q in selected]}, hits)
        checks = sufficiency(question, [quote for _, quote in selected], companies)
        state["model_events"].append(event)
        trace.set(sufficiency=checks, presentation=presentation)
        if not checks["sufficient"]:
            trace.set(gate_reason="insufficient_quote_support")
            return {"result": self.refused(state, "现有引文未覆盖问题的指标与必要信息，暂不能回答。", "insufficient_evidence")}
        chosen_hits = [hits[number - 1] for number, _ in selected]
        coverage = self.coverage_check({**state, "supported": chosen_hits})
        if coverage.get("result") is not None:
            return coverage
        sources = [{**hits[number - 1].to_dict(), "citation": number, "excerpt": quote} for number, quote in selected]
        if any(hit.chunk.source_type == "web" for hit in hits):
            chosen = {number for number, _ in selected}
            extra = [(i, excerpt(question, hit, companies)) for i, hit in enumerate(hits, 1) if i not in chosen]
            if extra:
                validate_selections({"evidence": [{"source": n, "quote": q} for n, q in extra]}, hits)
                sources.extend({**hits[n - 1].to_dict(), "citation": n, "excerpt": q} for n, q in extra)
                trace.set(supplemental_citations=[n for n, _ in extra])
        if mode == "extractive":
            text = "以下原文可供核对：\n\n" + "\n\n".join(
                f"[{s['citation']}] {s['chunk']['company']} · {s['chunk']['period']}\n{s['excerpt']}" for s in sources)
        trace.set(gate_reason="passed")
        trace.step("generation", mode=mode, sufficient=True, protocol="combined")
        return {"result": Answer(question, text + "\n\n" + DISCLAIMER, "answered", mode,
                                  "引文通过逐字校验与充分性检查", sources)}
