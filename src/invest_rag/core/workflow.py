"""确定性LangGraph编排，节点顺序及trace契约以S1为基线。"""

from dataclasses import replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer, Hit
from invest_rag.generation.compose import generate
from invest_rag.generation.context import excerpt
from invest_rag.generation.gate import gate
from invest_rag.guardrails.faithfulness import anchor_of
from invest_rag.guardrails.injection import input_injection_reason, scan_document
from invest_rag.guardrails.scope import policy_reason
from invest_rag.observability.trace import Trace
from invest_rag.retrieval.lexical import requested_row, table_labels
from invest_rag.retrieval.personnel import identity_role
from invest_rag.retrieval.router import Route, glossary_answer
from invest_rag.retrieval.table_context import adjacent_table_title


class WorkflowState(TypedDict, total=False):
    question: str
    filters: dict | None
    strategy: str
    fusion: str
    diversify: bool
    use_gate: bool
    enable_llm: bool
    conversation: str
    trace: Trace
    route: Route
    hits: list[Hit]
    supported: list[Hit]
    effective: dict
    result: Answer | None


class RAGWorkflow:
    def __init__(self, service):
        self.service = service
        graph = StateGraph(WorkflowState)
        graph.add_node("route", self.route)
        graph.add_node("input_guardrails", self.input_guardrails)
        graph.add_node("glossary_answer", self.glossary_answer)
        graph.add_node("retrieval", self.retrieval)
        graph.add_node("web_retrieval", self.web_retrieval)
        graph.add_node("gate", self.gate)
        graph.add_node("document_guardrails", self.document_guardrails)
        graph.add_node("coverage_check", self.coverage_check)
        graph.add_node("generation", self.generation)
        graph.add_edge(START, "route")
        graph.add_edge("route", "input_guardrails")
        graph.add_conditional_edges(
            "input_guardrails",
            self.after_input,
            {"stop": END, "direct": "glossary_answer", "retrieve": "retrieval"},
        )
        graph.add_edge("glossary_answer", END)
        graph.add_conditional_edges("retrieval", lambda _: "web" if service.web_retriever is not None else "local",
                                    {"web": "web_retrieval", "local": "gate"})
        graph.add_edge("web_retrieval", "gate")
        graph.add_edge("gate", "document_guardrails")
        graph.add_conditional_edges(
            "document_guardrails", self.after_evidence, {"stop": END, "continue": "coverage_check"}
        )
        graph.add_conditional_edges(
            "coverage_check", self.after_evidence, {"stop": END, "continue": "generation"}
        )
        graph.add_edge("generation", END)
        self.graph = graph.compile()

    @staticmethod
    def refused(state, reason, status):
        trace = state["trace"]
        trace.set(strategy="REFUSE")
        trace.step("refused", status=status)
        return Answer(
            state["question"], f"{reason}\n\n{DISCLAIMER}", status, "refusal", reason, trace=trace.to_dict()
        )

    def route(self, state: WorkflowState):
        route = self.service.router.route(state["question"], state["filters"])
        trace = state["trace"]
        trace.set(route=route.to_dict(), strategy=route.strategy)
        trace.step("route", strategy=route.strategy, reason=route.reason)
        return {"route": route}

    def input_guardrails(self, state: WorkflowState):
        trace = state["trace"]
        reason = policy_reason(state["question"])
        if reason:
            trace.set(gate_reason="policy")
            return {"result": self.refused(state, reason, "policy_refusal")}
        reason = input_injection_reason(state["question"])
        if reason:
            trace.set(gate_reason="input_injection")
            return {"result": self.refused(state, reason, "injection_refusal")}
        if identity_role(state["question"]):
            effective = self.service.retriever.infer_filters(state["question"], state["filters"], require_all=True)
            if not effective.get("period"):
                trace.set(gate_reason="report_period_required")
                return {"result": self.refused(state, "请指定要核对的报告年度，例如“科大讯飞2025年年报中的董事长是谁”。"
                    "历史年报不能据此确认现任人员。", "insufficient_evidence")}
        trace.step("input_guardrails")
        return {}

    @staticmethod
    def after_input(state: WorkflowState):
        if state.get("result") is not None:
            return "stop"
        return "direct" if state["route"].strategy == "DIRECT" else "retrieve"

    @staticmethod
    def after_evidence(state: WorkflowState):
        return "stop" if state.get("result") is not None else "continue"

    def glossary_answer(self, state: WorkflowState):
        trace, route = state["trace"], state["route"]
        trace.set(
            gate_reason="glossary",
            retrieval_skipped=True,
            retrieved=[],
            passed_gate=0,
            sufficiency={"sufficient": True, "source": "glossary"},
        )
        trace.step("glossary_answer", terms=route.glossary)
        return {
            "result": Answer(
                state["question"],
                f"{glossary_answer(route.glossary)}\n\n{DISCLAIMER}",
                "answered",
                "glossary",
                "概念直答，未检索入库报告",
                [],
                trace.to_dict(),
            )
        }

    def retrieval(self, state: WorkflowState):
        hits, effective = self.service._retrieve(
            state["question"],
            state["route"],
            state["filters"],
            state["strategy"],
            state["fusion"],
            state["diversify"],
        )
        trace = state["trace"]
        trace.set(filters=effective, rerank=self.service.retriever.last_rerank)
        if self.service.retriever.cache is not None:
            trace.set(retrieval_cache=self.service.retriever.last_cache)
        trace.set(
            retrieved=[
                {
                    "id": h.chunk.id,
                    "dense": round(h.dense_score, 4),
                    "bm25": round(h.bm25_score, 4),
                    "coverage": round(h.coverage, 4),
                    "fused_rank": h.fused_rank,
                    "rerank_score": None if h.rerank_score is None else round(h.rerank_score, 4),
                }
                for h in hits
            ]
        )
        trace.step(
            "retrieval", candidates=len(hits), rerank=self.service.retriever.last_rerank.get("enabled")
        )
        return {"hits": hits, "effective": effective}

    def gate(self, state: WorkflowState):
        hits = state["hits"]
        supported = []
        settings = self.service.settings
        web_settings = replace(settings, dense_threshold=settings.dense_threshold + settings.web_threshold_margin,
                               coverage_threshold=settings.coverage_threshold + settings.web_threshold_margin)
        for hit in hits:
            if hit.chunk.source_type == "web":
                # 网页不允许通过开发用use_gate=False绕过更严格的阈值。
                supported.extend(gate([hit], web_settings))
            elif not state["use_gate"] or gate([hit], settings):
                supported.append(hit)
        seen, deduped = set(), []
        for hit in supported:
            if hit.chunk.doc_id not in seen:
                seen.add(hit.chunk.doc_id)
                deduped.append(hit)
        state["trace"].step("gate", passed=len(deduped), of=len(hits), enabled=state["use_gate"])
        return {"supported": deduped}

    def web_retrieval(self, state: WorkflowState):
        retriever = self.service.web_retriever
        candidates = retriever.retrieve(state["question"], state["effective"])
        state["trace"].set(web=retriever.last_trace)
        state["trace"].step("web_retrieval", candidates=len(candidates),
                            quarantined=len(retriever.last_trace["quarantined"]),
                            errors=len(retriever.last_trace["errors"]))
        return {"hits": state["hits"] + candidates}

    def document_guardrails(self, state: WorkflowState):
        trace = state["trace"]
        quarantined, clean = [], []
        for hit in state["supported"]:
            findings = scan_document(hit.chunk.parent_text or hit.chunk.text)
            if findings:
                quarantined.append({"id": hit.chunk.id, "doc_id": hit.chunk.doc_id, "findings": findings})
            else:
                clean.append(hit)
        if quarantined:
            trace.set(injection_quarantined=quarantined)
        trace.set(passed_gate=len(clean))
        trace.step("document_guardrails", quarantined=len(quarantined))
        if clean:
            return {"supported": clean}
        if quarantined:
            trace.set(gate_reason="document_injection")
            result = self.refused(
                state,
                "检索到的文档内容中检测到疑似指令注入，已拒绝使用该证据。请核对来源文档。",
                "injection_refusal",
            )
        else:
            trace.set(gate_reason="no_supported_evidence")
            result = self.refused(
                state,
                "当前语料与过滤条件下没有足够证据回答。请核对公司、报告期，或导入相关公开文档。",
                "insufficient_evidence",
            )
        return {"supported": clean, "result": result}

    def coverage_check(self, state: WorkflowState):
        supported, effective, trace = state["supported"], state["effective"], state["trace"]
        for key in ["company", "period"]:
            values = effective.get(key, [])
            if isinstance(values, str):
                values = [values]
            if any(value not in {getattr(h.chunk, key) for h in supported} for value in values):
                trace.set(gate_reason="subject_not_covered")
                return {
                    "result": self.refused(
                        state,
                        "检索证据未覆盖问题要求的全部公司或报告期，暂不能完成对比。请缩小问题范围或补充语料。",
                        "insufficient_evidence",
                    )
                }
        companies, periods = effective.get("company", []), effective.get("period", [])
        if isinstance(companies, str):
            companies = [companies]
        if isinstance(periods, str):
            periods = [periods]
        available = {(hit.chunk.company, hit.chunk.period) for hit in supported}
        if any((company, period) not in available for company in companies for period in periods):
            trace.set(gate_reason="pair_not_covered")
            return {
                "result": self.refused(
                    state,
                    "证据缺少部分公司与报告期的组合，不能用其他公司的报告代替。请缩小对比范围或补充语料。",
                    "insufficient_evidence",
                )
            }
        trace.step("coverage_check", companies=companies, periods=periods)
        return {}

    def generation(self, state: WorkflowState):
        question, supported, trace = state["question"], state["supported"], state["trace"]
        row = requested_row(question, self.service.retriever.companies)
        anchor = anchor_of(question)
        supported = list(supported)
        for hit in list(supported):
            if hit.chunk.source_type != "report" or not anchor or row not in table_labels(hit.chunk.text):
                continue
            header = adjacent_table_title(hit, row, anchor, self.service.store)
            if header and len(supported) < 6 and all(h.chunk.id != header.chunk.id for h in supported):
                supported.append(header)
        answer, mode, notice, checks = generate(
            question,
            supported,
            self.service.retriever.companies,
            state["enable_llm"],
            conversation=state["conversation"],
        )
        trace.set(sufficiency=checks, gate_reason="passed" if state["use_gate"] else "gate_disabled")
        trace.step(
            "generation", mode=mode, sufficient=checks["sufficient"], conversation=bool(state["conversation"])
        )
        sources = []
        if state["use_gate"] and not checks["sufficient"]:
            trace.set(gate_reason="insufficient_quote_support")
            return {"result": self.refused(state, "引文未覆盖所问指标，暂不能回答。", "insufficient_evidence")}
        for index, hit in enumerate(supported, 1):
            source = hit.to_dict()
            source["citation"] = index
            source["excerpt"] = excerpt(question, hit, self.service.retriever.companies)
            sources.append(source)
        return {
            "result": Answer(
                question,
                answer,
                "answered",
                mode,
                notice or "检索证据通过相关性门控",
                sources,
                trace.to_dict(),
            )
        }
