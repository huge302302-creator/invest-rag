"""S5模型选择工具；代码约束范围、预算、停止、原文校验与反思后的再次验证。"""

import hashlib
import json
import re
from typing import Any

from langgraph.graph import END, START, StateGraph

from invest_rag.core.agent import AgentState, AgentWorkflow
from invest_rag.core.budget import BudgetExceeded
from invest_rag.generation.context import excerpt
from invest_rag.generation.planner import PlannerChat
from invest_rag.generation.presentation import render_multi_answer
from invest_rag.guardrails.faithfulness import sufficiency, validate_selections
from invest_rag.retrieval.table_context import resolve_table_context
from invest_rag.tools.calculator import number_catalog
from invest_rag.tools.registry import PlanContextRequired, PlanValidationError, ToolRegistry


class MultiState(AgentState, total=False):
    action: object
    arguments: object
    tool_calls: list[dict]
    calculations: list[dict]
    definitions: list[str]
    quote_receipts: list[dict]
    no_new: int
    evidence_keys: list[str]
    candidates_per_pair: int


class MultiToolWorkflow(AgentWorkflow):
    model: Any
    include_unselected_web = False
    def __init__(self, service, model=None, registry=None):
        self.service, self.model = service, model or PlannerChat()
        self.registry = registry or ToolRegistry(service, self.model, getattr(service, "tool_notify", None))
        graph = StateGraph(MultiState)
        for name, method in [("route", self.route), ("input_guardrails", self.input_guardrails),
                ("glossary_answer", self.glossary_answer), ("prepare", self.prepare), ("planning", self.planning),
                ("tool_execution", self.tool_execution), ("generation", self.agent_generation),
                ("reflection", self.reflection), ("finish", self.finish)]:
            graph.add_node(name, self.bounded(method))
        graph.add_edge(START, "route")
        graph.add_edge("route", "input_guardrails")
        graph.add_conditional_edges("input_guardrails", self.after_input,
            {"stop": "finish", "direct": "glossary_answer", "retrieve": "prepare"})
        graph.add_edge("glossary_answer", "finish")
        graph.add_conditional_edges("prepare", self.after_evidence, {"stop": "finish", "continue": "planning"})
        graph.add_conditional_edges("planning", self.after_planning,
            {"stop": "finish", "tool": "tool_execution", "generate": "generation"})
        graph.add_conditional_edges("tool_execution", self.after_tool,
            {"stop": "finish", "plan": "planning", "generate": "generation"})
        graph.add_conditional_edges("generation", lambda s: "reflect" if s.get("result") and s["result"].status == "answered" else "stop",
                                    {"reflect": "reflection", "stop": "finish"})
        graph.add_edge("reflection", "finish")
        graph.add_edge("finish", END)
        self.graph = graph.compile()

    def close(self):
        self.registry.close()

    def prepare(self, state):
        effective = self.service.retriever.infer_filters(state["question"], state["filters"], require_all=True)
        companies = effective.get("company", [])
        companies = [companies] if isinstance(companies, str) else companies
        quote_slots = len(companies) if self.requirements(state["question"])["quote"] else 0
        pairs = self.required_pairs(state["question"], effective)
        state["trace"].set(filters=effective, agent_mode="multi")
        state["trace"].step("prepare", tools=list(self.registry.schemas))
        output = {"effective": effective, "hits": [], "supported": [], "tool_calls": [], "calculations": [],
                "definitions": [], "quote_receipts": [], "no_new": 0, "evidence_keys": [],
                "candidates_per_pair": max(1, min(3, (6 - quote_slots) // max(1, len(pairs))))}
        if any(not values for values in effective.values()):
            state["trace"].set(gate_reason="scope_conflict")
            output["result"] = self.refused(state, "问题与筛选范围冲突，请调整筛选条件。", "insufficient_evidence")
        elif not effective.get("period") and any(term in state["question"] for term in ["董事长", "总经理", "法定代表人"]):
            state["trace"].set(gate_reason="report_period_required")
            output["result"] = self.refused(state,
                "请指定要核对的报告年度，例如“贵州茅台2024年年报中的董事长是谁”。当前工具查询年度报告，不能据历史报告确认现任人员。",
                "insufficient_evidence")
        elif not self.registry.describe({**state, **output}):
            state["trace"].set(gate_reason="report_scope_required")
            output["result"] = self.refused(state, "当前可用工具需要明确的公司和报告年度，请补充查询范围。", "insufficient_evidence")
        return output

    @staticmethod
    def requirements(question):
        return {"calculation": any(t in question for t in ["差额", "差值", "相差", "减去", "合计", "总和", "比例", "增幅", "增长率", "多少倍"]),
                "quote": any(t in question for t in ["当前股价", "最新股价", "行情", "当前价格", "现在股价"]),
                "glossary": any(t in question for t in ["解释", "什么是", "定义"])}

    @staticmethod
    def required_pairs(question, effective):
        companies, periods = effective.get("company", []), effective.get("period", [])
        companies = [companies] if isinstance(companies, str) else companies
        periods = [periods] if isinstance(periods, str) else periods
        positions = []
        for company in companies:
            aliases = [company] + (["茅台"] if company == "贵州茅台" else [])
            matches = [m for alias in aliases for m in re.finditer(re.escape(alias), question)]
            if matches:
                match = min(matches, key=lambda m: (m.start(), -len(m[0])))
                positions.append((match.start(), match.end(), company))
        positions.sort()
        bound: set[tuple[str, str]] = set()
        for index, (_, end, company) in enumerate(positions):
            until = positions[index + 1][0] if index + 1 < len(positions) else len(question)
            bound.update((company, year) for year in re.findall(r"20\d{2}", question[end:until]) if year in periods)
        if {c for c, _ in bound} == set(companies) and {p for _, p in bound} == set(periods):
            return bound
        return {(c, p) for c in companies for p in periods}

    def sufficient(self, state):
        required = self.requirements(state["question"])
        if required["calculation"] and not state["calculations"]:
            return False
        if required["quote"] and not state["quote_receipts"]:
            return False
        if required["glossary"] and not state["definitions"]:
            return False
        hits = state["hits"]
        if not hits:
            return False
        if not self.required_pairs(state["question"], state["effective"]) <= {
                (h.chunk.company, h.chunk.period) for h in hits if h.chunk.source_type != "quote"}:
            return False
        for key in ["company", "period"]:
            values = state["effective"].get(key, [])
            values = [values] if isinstance(values, str) else values
            if any(value not in {getattr(h.chunk, key) for h in hits} for value in values):
                return False
        companies = sorted(set(self.service.retriever.companies) | {h.chunk.company for h in hits})
        return sufficiency(state["question"], [excerpt(state["question"], h, companies) for h in hits], companies)["sufficient"]

    def planning(self, state):
        if len(state["tool_calls"]) >= self.service.settings.multi_max_tools:
            raise BudgetExceeded("tool_count")
        numbers = number_catalog(state["hits"])
        # 目录只向模型暴露有限候选；原始ID仍绑定全文中的精确位置。
        shown = []
        for source in range(1, len(state["hits"]) + 1):
            scoped = [n for n in numbers if n["source"] == source]
            scoped.sort(key=lambda n: (-sum(term in n["context"] for term in ["研发投入", "营业收入", "净利润"]), n["start"]))
            shown.extend(scoped[:8])
        evidence = [{"source": i, "company": h.chunk.company, "period": h.chunk.period,
                     "type": h.chunk.source_type, "preview": excerpt(state["question"], h, [h.chunk.company])[:240]}
                    for i, h in enumerate(state["hits"], 1)]
        tools = self.registry.describe(state)
        history = [{k: r[k] for k in ["id", "tool", "arguments", "status", "new_evidence", "outcome", "error_reason", "retrieval_quality"] if k in r} for r in state["tool_calls"]]
        for attempt in range(2):
            try:
                payload = self.model.plan(state["question"], state["effective"], tools, history,
                    evidence, shown, self.requirements(state["question"]), state["budget"])
                action, arguments = self.registry.validate(payload, state)
                if action.tool != "finish" and action.tool not in {tool["name"] for tool in tools}:
                    raise PlanValidationError("tool_not_available", ["tool"])
                raw_arguments = payload.get("arguments", {})
                filled = sorted(set(action.arguments) - set(raw_arguments))
                if filled:
                    state["trace"].step("planning_arguments_completed", tool=action.tool, fields=filled,
                                        source="unique_bound_question_scope")
                break
            except PlanContextRequired as exc:
                state["trace"].set(gate_reason="report_scope_required", planning_error=exc.details())
                return {"result": self.refused(state, "年报检索缺少明确的公司或报告年度，请补充后再查询。", "insufficient_evidence")}
            except (PlanValidationError, json.JSONDecodeError) as exc:
                error = exc if isinstance(exc, PlanValidationError) else PlanValidationError("invalid_planner_json")
                details = error.details()
                state["model_events"].append({"purpose": "planning", "validation_failed": True, "attempt": attempt + 1, **details})
                state["trace"].step("planning_validation", attempt=attempt + 1, **details)
                if not error.recoverable or attempt == 1:
                    state["trace"].set(gate_reason="planner_arguments_invalid", planning_error=details)
                    return {"result": self.refused(state,
                        "规划器未能生成符合工具要求的参数，本次未执行该工具。请核对公司、报告年度或重试。", "planning_failed")}
                history.append({"event": "planning_validation", **details,
                                "instruction": "依据当前工具schema和原问题范围修正参数，仅剩一次纠正机会；不能编造公司、年度、代码或依赖。"})
                state["trace"].step("planning_retry", attempt=2)
        state["trace"].step("planning", tool=action.tool, depends_on=action.depends_on)
        if action.tool == "finish" and not self.sufficient(state):
            state["trace"].set(gate_reason="planner_stopped_without_evidence")
            return {"result": self.refused(state, "规划器已停止，但证据尚不足以覆盖问题。", "insufficient_evidence")}
        return {"action": action, "arguments": arguments}

    @staticmethod
    def after_planning(state):
        if state.get("result") is not None:
            return "stop"
        return "generate" if state["action"].tool == "finish" else "tool"

    def tool_execution(self, state):
        action = state["action"]
        before = set(state["evidence_keys"])
        record = {"id": f"t{len(state['tool_calls']) + 1}", "tool": action.tool,
                  "arguments": action.arguments, "depends_on": action.depends_on, "status": "ok", "new_evidence": 0}
        try:
            result = self.registry.execute(action, state["arguments"], state)
            for field in ["retrieval_quality", "assessment_snapshot", "retrieval_cache"]:
                if field in result:
                    record[field] = result[field]
            for hit in result["hits"]:
                scope = (hit.chunk.company, hit.chunk.period, hit.chunk.source_type)
                scoped_count = sum((h.chunk.company, h.chunk.period, h.chunk.source_type) == scope for h in state["hits"])
                if scoped_count >= (1 if hit.chunk.source_type == "quote" else state["candidates_per_pair"]):
                    continue
                identity = f"{hit.chunk.company}:{hit.chunk.period}:{hit.chunk.source_url}:{hit.chunk.page}:{hit.chunk.source_type}"
                key = hashlib.sha256(identity.encode()).hexdigest()
                if key not in state["evidence_keys"] and len(state["hits"]) < 6:
                    state["hits"].append(hit)
                    state["evidence_keys"].append(key)
            for field, target in [("calculation", "calculations"), ("glossary", "definitions"), ("quote_receipt", "quote_receipts")]:
                if result[field] is not None:
                    receipt_identity = ({k: result[field][k] for k in ["code", "company", "provider_time", "price"]}
                                if field == "quote_receipt" else result[field])
                    key = hashlib.sha256(json.dumps(receipt_identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                    if key not in state["evidence_keys"]:
                        state[target].append(result[field])
                        state["evidence_keys"].append(key)
            record.update(source_ids=[h.chunk.id for h in result["hits"]], quarantined=result["quarantined"])
            record["evidence_snapshot"] = [h.to_dict() for h in result["hits"]]
            record["result_sha256"] = hashlib.sha256(json.dumps(record["evidence_snapshot"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        except BudgetExceeded:
            raise
        except Exception as exc:
            record.update(status="failed", error=type(exc).__name__)
            if isinstance(exc, ValueError):
                record["error_reason"] = str(exc)[:180]
        record["new_evidence"] = len(set(state["evidence_keys"]) - before)
        record["outcome"] = "new_evidence" if record["new_evidence"] else "no_usable_evidence"
        state["tool_calls"].append(record)
        no_new = 0 if record["new_evidence"] else state["no_new"] + 1
        state["trace"].step("tool_execution", **record)
        if no_new >= 2 and not self.sufficient(state):
            state["trace"].set(gate_reason="two_calls_without_new_evidence")
            return {"result": self.refused(state, "连续两次工具调用没有新增可用证据，已停止。", "insufficient_evidence"), "no_new": no_new}
        return {"hits": state["hits"], "supported": state["hits"], "no_new": no_new,
                "tool_calls": state["tool_calls"], "calculations": state["calculations"],
                "definitions": state["definitions"], "quote_receipts": state["quote_receipts"], "evidence_keys": state["evidence_keys"]}

    def after_tool(self, state):
        if state.get("result") is not None:
            return "stop"
        return "generate" if self.sufficient(state) else "plan"

    def agent_generation(self, state):
        output = super().agent_generation(state)
        result = output.get("result")
        if result is None or result.status != "answered":
            return output
        stores = [self.service.store]
        web = self.service.web_retriever
        if web is not None:
            stores.extend(index.store for index in getattr(web, "indexes", {}).values())
        hits = list(state["hits"])
        links: list[dict] = []
        extra_sources: list[dict] = []
        for source in result.sources:
            context = resolve_table_context(hits[source["citation"] - 1], source["excerpt"], state["question"], stores)
            if context["missing"]:
                state["trace"].set(gate_reason="missing_table_context", table_context_missing={
                    "citation": source["citation"], "fields": context["missing"]})
                return {"result": self.refused(state, "金额引文缺少可核验的单位依据，暂不能回答。", "insufficient_evidence")}
            for header in context["headers"]:
                found = next((s for s in [*result.sources, *extra_sources]
                              if s["chunk"]["id"] == header["hit"].chunk.id), None)
                if found is None:
                    if len(result.sources) + len(extra_sources) >= 6:
                        state["trace"].set(gate_reason="table_context_citation_limit")
                        return {"result": self.refused(state, "单位与表头证据超出本次引用容量，暂不能完整回答。", "insufficient_evidence")}
                    hits.append(header["hit"])
                    found = {**header["hit"].to_dict(), "citation": len(hits), "excerpt": header["quote"]}
                    extra_sources.append(found)
                links.append({"value_citation": source["citation"], "context_citation": found["citation"],
                              "reason": header["reason"], "evidence": found})
        if links:
            result.sources.extend(extra_sources)
            validate_selections({"evidence": [{"source": s["citation"], "quote": s["excerpt"]} for s in result.sources]}, hits)
            state["trace"].step("table_context", links=links)
        return {**output, "hits": hits, "supported": hits}

    def reflection(self, state):
        result = state["result"]
        if not self.required_pairs(state["question"], state["effective"]) <= {
                (s["chunk"]["company"], s["chunk"]["period"]) for s in result.sources if s["chunk"]["source_type"] != "quote"}:
            state["trace"].set(gate_reason="selected_pairs_incomplete")
            return {"result": self.refused(state, "最终引用未覆盖要求的公司与年度配对，暂不能回答。", "insufficient_evidence")}
        for key in ["company", "period"]:
            required = state["effective"].get(key, [])
            required = [required] if isinstance(required, str) else required
            if any(value not in {s["chunk"][key] for s in result.sources} for value in required):
                state["trace"].set(gate_reason="selected_sources_incomplete")
                return {"result": self.refused(state, "最终选摘未覆盖全部主体或年度，暂不能回答。", "insufficient_evidence")}
        if any(item[side]["source"] not in {s["citation"] for s in result.sources}
               for item in state["calculations"] for side in ["left", "right"]):
            state["trace"].set(gate_reason="calculation_sources_incomplete")
            return {"result": self.refused(state, "计算操作数缺少最终原文引用，暂不能回答。", "insufficient_evidence")}
        by_number = {s["citation"]: s for s in result.sources}
        for item in state["calculations"]:
            for side in ["left", "right"]:
                number = item[side]
                source = by_number[number["source"]]
                parent = source["chunk"]["parent_text"] or source["chunk"]["text"]
                start = parent.find(source["excerpt"])
                if not start <= number["start"] < number["end"] <= start + len(source["excerpt"]):
                    state["trace"].set(gate_reason="calculation_span_not_quoted")
                    return {"result": self.refused(state, "计算数值未出现在最终引文范围内，暂不能回答。", "insufficient_evidence")}
        context_links = [link for step in state["trace"].steps if step["step"] == "table_context" for link in step["links"]]
        result.answer = render_multi_answer(result.sources, state["calculations"], state["definitions"], context_links)
        sources = [{"source": s["citation"], "quote": s["excerpt"],
                    "provenance": {k: s["chunk"][k] for k in ["company", "period", "title", "source_url", "page", "source_type", "fetched_at"]}}
                   for s in result.sources]
        payload = self.model.reflect(state["question"], result.answer, sources, state["calculations"], state["budget"])
        try:
            if (not isinstance(payload, dict) or set(payload) != {"approved", "sources"}
                    or type(payload["approved"]) is not bool or not isinstance(payload["sources"], list)
                    or any(type(n) is not int for n in payload["sources"])):
                raise ValueError("反思结构无效")
            expected = {s["source"] for s in sources}
            if set(payload["sources"]) != expected:
                raise ValueError("反思未覆盖实际引用")
            validate_selections({"evidence": sources}, state["hits"])
        except ValueError:
            state["model_events"].append({"purpose": "reflection", "validation_failed": True})
            raise
        state["trace"].step("reflection", approved=payload["approved"], sources=payload["sources"])
        if not payload["approved"]:
            state["trace"].set(gate_reason="reflection_rejected")
            return {"result": self.refused(state, "反思检查未确认引文支持结论，已停止回答。", "insufficient_evidence")}
        return {"result": result}

    def finish(self, state):
        state["trace"].set(tools=state.get("tool_calls", []), calculations=state.get("calculations", []),
                           quote_receipts=state.get("quote_receipts", []),
                           cost_warning=len(state.get("tool_calls", [])) >= self.service.settings.multi_warn_tools,
                           stop_reason=state["trace"].data.get("gate_reason"))
        return super().finish(state)
