"""五个固定工具、严格参数schema、成本说明与可审计执行结果。"""

import time
from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from invest_rag.generation.gate import gate
from invest_rag.guardrails.injection import input_injection_reason, scan_document
from invest_rag.guardrails.scope import policy_reason
from invest_rag.retrieval.router import glossary_answer, glossary_terms
from invest_rag.tools.calculator import calculate, number_catalog
from invest_rag.tools.quote import QuoteSource

TOOL_TIMEOUTS = {"report_search": 15, "web_search": 60, "quote": 15, "calculator": 1, "glossary": 1}


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReportArgs(Arguments):
    question: str = Field(min_length=2, max_length=500)
    company: str = Field(min_length=2, max_length=100)
    period: str = Field(pattern=r"^20\d{2}$")


class WebArgs(ReportArgs):
    search_query: str | None = Field(default=None, min_length=2, max_length=160)


class QuoteArgs(Arguments):
    company: str = Field(min_length=2, max_length=100)
    code: str = Field(pattern=r"^[036]\d{5}$")


class CalculatorArgs(Arguments):
    operation: Literal["subtract", "add", "ratio", "percent_change"]
    left: str = Field(pattern=r"^e\d+n\d+$")
    right: str = Field(pattern=r"^e\d+n\d+$")


class GlossaryArgs(Arguments):
    term: str = Field(min_length=2, max_length=60)


class Action(Arguments):
    tool: Literal["report_search", "web_search", "quote", "calculator", "glossary", "finish"]
    arguments: dict = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list, max_length=8)


class PlanValidationError(ValueError):
    def __init__(self, code, fields=(), recoverable=True):
        super().__init__(code)
        self.code, self.fields, self.recoverable = code, list(fields), recoverable

    def details(self):
        return {"code": self.code, "fields": self.fields, "recoverable": self.recoverable}


class PlanContextRequired(PlanValidationError):
    pass


def schema_error(exc, code):
    fields = sorted({str(error["loc"][0]) for error in exc.errors(include_input=False, include_url=False) if error["loc"]})
    return PlanValidationError(code, fields)


class ToolRegistry:
    schemas: dict[str, type[Arguments]] = {"report_search": ReportArgs, "web_search": WebArgs, "quote": QuoteArgs,
               "calculator": CalculatorArgs, "glossary": GlossaryArgs}
    descriptions = {"report_search": "在本地年报中按公司与年度检索，优先使用",
                    "web_search": "本地不足时搜索巨潮公告全文，证券代码须经官方主体核验",
                    "quote": "腾讯财经行情快照，非报告，包含提供方时刻，不能用于预测",
                    "calculator": "对已检索数字目录中的ID执行Decimal计算；不能提交数字常量或表达式",
                    "glossary": "内置术语解释，明确标注非报告"}

    def __init__(self, service, model, notify=None):
        self.service, self.model, self.notify = service, model, notify or (lambda _: None)
        self.quote = QuoteSource(service.web_retriever.source) if service.web_retriever is not None else None

    def close(self):
        if self.quote is not None:
            self.quote.close()

    def describe(self, state=None):
        doc_types = state["effective"].get("doc_type") if state is not None else None
        if isinstance(doc_types, str):
            doc_types = [doc_types]
        available = sorted({(c.company, c.period) for c in self.service.store.chunks
                            if doc_types is None or c.doc_type in doc_types})
        names = set(self.schemas)
        if state is not None:
            companies, periods = state["effective"].get("company", []), state["effective"].get("period", [])
            companies = [companies] if isinstance(companies, str) else companies
            periods = [periods] if isinstance(periods, str) else periods
            if not any(c in companies and p in periods for c, p in available):
                names.discard("report_search")
            if not companies or not periods or (doc_types is not None and "年报" not in doc_types):
                names.discard("web_search")
            if not any(t in state["question"] for t in ["行情", "股价", "价格"]):
                names.discard("quote")
            if not any(t in state["question"] for t in ["解释", "什么是", "定义"]):
                names.discard("glossary")
            if not state["hits"] or not any(t in state["question"] for t in ["差", "减", "合计", "总和", "比例", "增幅", "增长率", "倍"]):
                names.discard("calculator")
        return [{"name": name, "description": self.descriptions[name],
                 **({"available_reports": [{"company": c, "period": p} for c, p in available]} if name == "report_search" else {}),
                 "parameters": schema.model_json_schema(), "timeout_seconds": TOOL_TIMEOUTS[name],
                 "cost": "local CPU" if name in {"report_search", "calculator", "glossary"} else "public network; no paid market subscription"}
                for name, schema in self.schemas.items() if name in names]

    @staticmethod
    def scope(state, arguments):
        for key in ["company", "period"]:
            value = getattr(arguments, key, None)
            if value is None:
                continue
            allowed = state["effective"].get(key, [])
            allowed = [allowed] if isinstance(allowed, str) else allowed
            if value not in allowed:
                raise ValueError("工具主体或报告期超出原问题范围")
        question = getattr(arguments, "question", "")
        if input_injection_reason(question) or policy_reason(question):
            raise ValueError("工具子问题包含越界或注入指令")

    def validate(self, payload, state):
        try:
            action = Action.model_validate(payload)
        except ValidationError as exc:
            raise schema_error(exc, "invalid_action_schema") from exc
        known = {r["id"] for r in state["tool_calls"] if r["status"] == "ok"}
        if any(step not in known for step in action.depends_on):
            raise PlanValidationError("unresolved_dependency", ["depends_on"])
        if action.tool == "finish":
            if action.arguments:
                raise PlanValidationError("finish_arguments_not_empty", ["arguments"])
            return action, None
        if action.tool in {"report_search", "web_search"}:
            fields = dict(action.arguments)
            bound = {key: state["effective"].get(key, []) for key in ["company", "period"]}
            bound = {key: list(dict.fromkeys([value] if isinstance(value, str) else value)) for key, value in bound.items()}
            unknown = [key for key, values in bound.items() if not values]
            if unknown:
                raise PlanContextRequired("report_scope_required", unknown, recoverable=False)
            for key, choices in bound.items():
                if key not in fields and len(choices) == 1:
                    fields[key] = choices[0]
            if "question" not in fields and all(len(v) == 1 for v in bound.values()) and len(state["question"]) <= 500:
                fields["question"] = state["question"]
            action = action.model_copy(update={"arguments": fields})
        try:
            arguments = self.schemas[action.tool].model_validate(action.arguments)
        except ValidationError as exc:
            raise schema_error(exc, "invalid_tool_arguments") from exc
        try:
            self.scope(state, arguments)
        except ValueError as exc:
            raise PlanValidationError("scope_or_injection_rejected", recoverable=False) from exc
        if isinstance(arguments, WebArgs) and arguments.search_query:
            import re

            if not re.fullmatch(r"[\w\u4e00-\u9fff\s（）()·.-]+", arguments.search_query) or scan_document(arguments.search_query):
                raise PlanValidationError("unsafe_search_query", ["search_query"], recoverable=False)
        if action.tool == "quote" and not any(term in state["question"] for term in ["行情", "股价", "价格"]):
            raise PlanValidationError("unrequested_quote", recoverable=False)
        if action.tool == "calculator" and not any(term in state["question"] for term in ["差", "减", "合计", "总和", "比例", "增幅", "增长率", "倍"]):
            raise PlanValidationError("unrequested_calculation", recoverable=False)
        return action, arguments

    def execute(self, action, arguments, state):
        budget, tool = state["budget"], action.tool
        budget.check()
        call_id = f"t{len(state['tool_calls']) + 1}"
        self.notify({"phase": "start", "id": call_id, "tool": tool,
                     "arguments": arguments.model_dump(), "depends_on": action.depends_on})
        started = time.monotonic()
        result: dict[str, Any] = {"hits": [], "calculation": None, "glossary": None, "quote_receipt": None}
        try:
            if tool in {"report_search", "web_search", "quote"}:
                budget.retrieve()
            if tool in {"report_search", "web_search"}:
                filters = {**state["effective"], "company": arguments.company, "period": arguments.period}
                options = {k: state[k] for k in ("strategy", "fusion", "diversify") if k in state}
            if tool == "report_search":
                result["hits"] = self.service.retriever.search(arguments.question, filters, **options)[0]
                if self.service.retriever.cache is not None:
                    result["retrieval_cache"] = dict(self.service.retriever.last_cache)
            elif tool == "web_search":
                query = arguments.search_query or self.model.rewrite(arguments.question, filters, budget)
                result["hits"] = self.service.web_retriever.retrieve(arguments.question, filters, search_query=query, **options)
            elif tool == "quote":
                if self.quote is None:
                    raise ValueError("行情来源不可用")
                hit, receipt = self.quote.fetch(arguments.company, arguments.code)
                result.update(hits=[hit], quote_receipt=receipt)
            elif tool == "calculator":
                result["calculation"] = calculate(arguments.operation, arguments.left, arguments.right,
                                                    number_catalog(state["hits"]), state["effective"].get("period", []))
            elif tool == "glossary":
                terms = glossary_terms(arguments.term)
                if not terms or not any(term in state["question"] for term in terms) and arguments.term not in state["question"]:
                    raise ValueError("没有匹配原问题的术语")
                result["glossary"] = glossary_answer(terms)
            clean, quarantined = [], []
            for hit in result["hits"]:
                findings = scan_document(hit.chunk.parent_text or hit.chunk.text)
                if findings:
                    quarantined.append({"id": hit.chunk.id, "findings": findings})
                    continue
                settings = self.service.settings
                if hit.chunk.source_type == "web":
                    settings = replace(settings, dense_threshold=settings.dense_threshold + settings.web_threshold_margin,
                                       coverage_threshold=settings.coverage_threshold + settings.web_threshold_margin)
                if hit.chunk.source_type == "quote" and result["quote_receipt"] is not None or gate([hit], settings):
                    clean.append(hit)
            # 门控后按原始页面去重；多个候选交给选摘器判断口径，而非过早固定首条。
            selected, seen = [], set()
            counts: dict[tuple[str, str, str], int] = {}
            limit = state.get("candidates_per_pair", 1)
            for hit in clean:
                key = (hit.chunk.company, hit.chunk.period, hit.chunk.source_type)
                page = (*key, hit.chunk.source_url, hit.chunk.page)
                if page not in seen and counts.get(key, 0) < limit:
                    seen.add(page)
                    counts[key] = counts.get(key, 0) + 1
                    selected.append(hit)
            result["hits"] = selected
            result["quarantined"] = quarantined
            budget.check()
            return result
        finally:
            self.notify({"phase": "end", "id": call_id, "tool": tool})
            if time.monotonic() - started > TOOL_TIMEOUTS[tool]:
                from invest_rag.core.budget import BudgetExceeded

                raise BudgetExceeded("tool_timeout:" + tool)
