"""S4确定性单工具反馈环，最多一次web补检，LLM不决定状态边。"""

from typing import Any

from langgraph.graph import END, START, StateGraph

from invest_rag.core.budget import BudgetExceeded, RequestBudget
from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer
from invest_rag.core.workflow import RAGWorkflow, WorkflowState
from invest_rag.generation.agent_model import AgentChat
from invest_rag.generation.context import excerpt
from invest_rag.guardrails.faithfulness import sufficiency, validate_selections


class AgentState(WorkflowState, total=False):
    budget: RequestBudget
    web_tries: int
    search_query: str | None
    model_events: list[dict]


class AgentWorkflow(RAGWorkflow):
    graph: Any
    def __init__(self, service, model=None):
        self.service, self.model = service, model or AgentChat()
        graph = StateGraph(AgentState)
        for name, method in [
            ("route", self.route), ("input_guardrails", self.input_guardrails),
            ("glossary_answer", self.glossary_answer), ("retrieval", self.local_retrieval),
            ("gate", self.gate), ("document_guardrails", self.document_guardrails),
            ("coverage_check", self.coverage_check), ("rewrite_query", self.rewrite_query),
            ("web_search", self.web_search), ("generation", self.agent_generation), ("finish", self.finish),
        ]:
            graph.add_node(name, self.bounded(method))
        graph.add_edge(START, "route")
        graph.add_edge("route", "input_guardrails")
        graph.add_conditional_edges("input_guardrails", self.after_input,
                                    {"stop": "finish", "direct": "glossary_answer", "retrieve": "retrieval"})
        graph.add_edge("glossary_answer", "finish")
        graph.add_conditional_edges("retrieval", self.after_evidence, {"stop": "finish", "continue": "gate"})
        graph.add_edge("gate", "document_guardrails")
        graph.add_conditional_edges("document_guardrails", self.after_assessment,
                                    {"stop": "finish", "retry": "rewrite_query", "continue": "coverage_check"})
        graph.add_conditional_edges("coverage_check", self.after_assessment,
                                    {"stop": "finish", "retry": "rewrite_query", "continue": "generation"})
        graph.add_conditional_edges("rewrite_query", self.after_evidence,
                                    {"stop": "finish", "continue": "web_search"})
        graph.add_conditional_edges("web_search", self.after_evidence, {"stop": "finish", "continue": "gate"})
        graph.add_edge("generation", "finish")
        graph.add_edge("finish", END)
        self.graph = graph.compile()

    def bounded(self, method):
        def run(state):
            if method.__name__ == "finish":
                return method(state)
            # 输入护栏必须执行，早前节点发生预算拒答时跳过其他工作。
            if state.get("result") is not None and method.__name__ not in {"input_guardrails", "rewrite_query", "reflection"}:
                return {}
            try:
                state["budget"].check()
                output = method(state)
                state["budget"].check()
                return output
            except BudgetExceeded as exc:
                state["trace"].set(gate_reason="budget_exceeded", budget_exceeded=str(exc))
                return {"result": self.refused(state, "本次任务已达到预算上限，未继续检索或生成。", "budget_exceeded")}
            except Exception as exc:
                state["trace"].set(gate_reason="tool_failure", tool_error=type(exc).__name__, failure_step=method.__name__)
                return {"result": self.refused(state, "本次工具调用失败，未生成缺少证据的回答。", "tool_failure")}
        return run

    @staticmethod
    def refused(state, reason, status):
        # 中间证据不足只记录待定结果，最终节点统一记录真正的拒答。
        return Answer(state["question"], f"{reason}\n\n{DISCLAIMER}", status, "refusal", reason)

    @staticmethod
    def after_assessment(state):
        result = state.get("result")
        if result is None:
            return "continue"
        if result.status == "insufficient_evidence" and state["web_tries"] == 0:
            return "retry"
        return "stop"

    def local_retrieval(self, state):
        state["budget"].retrieve()
        return super().retrieval(state)

    def rewrite_query(self, state):
        if state["web_tries"] >= 1:
            raise BudgetExceeded("web_retry_limit")
        if state["budget"].retrievals >= self.service.settings.agent_max_retrievals:
            raise BudgetExceeded("retrieval_count")
        # 第一次待定拒答在这里解除；主体过滤条件保持不变。
        state["result"] = None
        state["web_tries"] = 1
        try:
            query = self.model.rewrite(state["question"], state["effective"], state["budget"])
            fallback = False
        except ValueError:
            # 丢弃无效模型输出；None 让来源工具逐个公司/年度构造原有的确定性检索词。
            query, fallback = None, True
        state["trace"].step("rewrite_query", query=query, web_tries=1, fallback=fallback)
        return {"result": None, "web_tries": 1, "search_query": query}

    def web_search(self, state):
        if state["web_tries"] != 1 or self.service.web_retriever is None:
            raise ValueError("网页补检工具不可用")
        state["budget"].retrieve()
        retriever = self.service.web_retriever
        hits = retriever.retrieve(state["question"], state["effective"], search_query=state["search_query"])
        state["trace"].set(web=retriever.last_trace)
        state["trace"].step("web_search", candidates=len(hits), web_tries=1)
        # 追加后再走原门控、注入隔离与主体覆盖。用原问题计算相似度，不用改写词替换问题。
        return {"hits": state["hits"] + hits, "supported": [], "result": None}

    def agent_generation(self, state):
        hits, question, budget = state["supported"], state["question"], state["budget"]
        companies = sorted(set(self.service.retriever.companies) | {h.chunk.company for h in hits})
        local = [(i, excerpt(question, hit, companies)) for i, hit in enumerate(hits, 1)]
        event = {"purpose": "evidence_selection", "validation_failed": False, "fallback": False}
        try:
            selected = self.model.select(question, hits, state["conversation"], budget)
            if not selected:
                state["model_events"].append({**event, "no_evidence_selected": True})
                state["trace"].set(gate_reason="model_no_evidence")
                return {"result": self.refused(state, "模型未选出支持问题的原文证据，已停止回答。", "insufficient_evidence")}
            # 即使替换了模型适配器，工作流仍执行同一个原文校验。
            selected = validate_selections({"evidence": [{"source": n, "quote": q} for n, q in selected]}, hits)
            mode = "llm_extractive"
        except BudgetExceeded:
            raise
        except ValueError:
            event.update(validation_failed=True, fallback=True)
            selected, mode = local, "extractive"
        except Exception as exc:
            event.update(fallback=True, provider_error=type(exc).__name__)
            selected, mode = local, "extractive"
        if getattr(self, "include_unselected_web", True) and any(h.chunk.source_type == "web" for h in hits):
            chosen = {n for n, _ in selected}
            selected += [(n, q) for n, q in local if n not in chosen]
        checks = sufficiency(question, [q for _, q in selected], companies)
        if not checks["sufficient"]:
            selected, mode = local, "extractive"
            event.update(fallback=True, insufficient_selection=True)
            checks = sufficiency(question, [q for _, q in selected], companies)
        state["model_events"].append(event)
        state["trace"].set(sufficiency=checks)
        if not checks["sufficient"]:
            state["trace"].set(gate_reason="insufficient_quote_support")
            return {"result": self.refused(state, "现有引文未覆盖问题的指标与必要信息，暂不能回答。", "insufficient_evidence")}
        validate_selections({"evidence": [{"source": n, "quote": q} for n, q in selected]}, hits)
        lines = ["以下原文可供核对（保留各自单位与口径，来源差异并列展示）："]
        sources: list[dict] = []
        for number, quote in selected:
            hit = hits[number - 1]
            chunk = hit.chunk
            lines.append(f"\n[{number}] {chunk.company} · {chunk.period} · {chunk.source_type} · 抓取时间 {chunk.fetched_at or '未记录'}\n{quote}")
            if not any(s["citation"] == number for s in sources):
                sources.append({**hit.to_dict(), "citation": number, "excerpt": quote})
        lines.append("\n" + DISCLAIMER)
        state["trace"].set(gate_reason="passed")
        state["trace"].step("generation", mode=mode, sufficient=True)
        return {"result": Answer(question, "\n".join(lines), "answered", mode,
                                  "引文通过逐字校验与充分性检查", sources)}

    def finish(self, state):
        trace, result = state["trace"], state.get("result")
        if result is None:
            result = self.refused(state, "任务未产生有效结果。", "tool_failure")
            trace.set(gate_reason="tool_failure")
        trace.set(agent={"web_tries": state["web_tries"], "model_events": state["model_events"],
                         "budget": state["budget"].to_dict()})
        if result.status != "answered":
            trace.set(strategy="REFUSE")
            trace.step("refused", status=result.status)
        result.trace = trace.to_dict()
        return {"result": result}
