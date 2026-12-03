import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.agent_runner import IsolatedAgentRunner
from invest_rag.core.budget import RequestBudget
from invest_rag.core.config import Settings
from invest_rag.core.multi_agent import MultiToolWorkflow
from invest_rag.core.pipeline import RAGService
from invest_rag.data.online import PublicSourceClient
from invest_rag.indexing.store import IndexStore
from invest_rag.observability.trace import Trace
from invest_rag.tools.calculator import calculate, number_catalog
from invest_rag.tools.quote import QuoteSource
from invest_rag.tools.registry import ToolRegistry


@pytest.fixture
def service(tmp_path):
    write_doc(tmp_path, company="甲公司", period="2024", body="营业收入为100亿元。")
    write_doc(tmp_path, "b", "乙公司", "2024", "营业收入为120亿元。")
    settings = replace(Settings(), corpus_dir=tmp_path, dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    return RAGService(IndexStore.build(settings, encoder, persist=False), encoder, settings)


def values(service, question, filters):
    return {"question": question, "filters": filters, "strategy": "hybrid", "fusion": "rrf",
            "diversify": True, "use_gate": True, "enable_llm": True, "conversation": "", "trace": Trace(),
            "budget": RequestBudget(service.settings), "result": None, "web_tries": 0, "model_events": []}


def search(company):
    return {"tool": "report_search", "arguments": {"company": company, "period": "2024", "question": f"{company}2024年营业收入"}, "depends_on": []}


class FakePlanner:
    def __init__(self, actions, reflected=None):
        self.actions = iter(actions)
        self.reflected = reflected
        self.reflections = 0

    def plan(self, *args):
        return next(self.actions)

    def select(self, question, hits, conversation, budget):
        return [(i, h.chunk.parent_text) for i, h in enumerate(hits, 1)]

    def reflect(self, question, draft, sources, calculations, budget):
        self.reflections += 1
        return self.reflected or {"approved": True, "sources": [s["source"] for s in sources]}


def test_two_local_tools_and_source_bound_calculation(service):
    planner = FakePlanner([search("甲公司"), search("乙公司"), {"tool": "calculator",
        "arguments": {"operation": "subtract", "left": "e2n0", "right": "e1n0"}, "depends_on": ["t1", "t2"]}])
    settings = replace(service.settings, agent_max_retrievals=8)
    service.settings = settings
    state = values(service, "甲公司和乙公司2024年营业收入相差多少？", {"company": ["甲公司", "乙公司"], "period": "2024"})
    result = MultiToolWorkflow(service, planner).graph.invoke(state, {"recursion_limit": 64})["result"]
    assert result.status == "answered" and "差额为 2,000,000,000 元" in result.answer
    assert "乙公司 2024年 120 亿元 [2]" in result.answer
    assert "e2n0" not in result.answer and "PDF第5页" in result.answer
    assert [r["tool"] for r in result.trace["tools"]] == ["report_search", "report_search", "calculator"]
    assert planner.reflections == 1 and result.trace["calculations"][0]["left"]["literal"] == "120"


def test_web_alternative_page_survives_and_unselected_page_is_not_appended(service, monkeypatch):
    from types import SimpleNamespace

    from invest_rag.core.models import Hit

    original = service.store.chunks[0]
    texts = ["母公司附注：营业收入和营业成本，只有上期数值6072.98元。",
             "2024年合并营业收入为100亿元。", "2024年营业收入市场背景分析。"]
    hits = [Hit(replace(original, id=f"page{i}", page=i, parent_text=text, text=text,
                        source_type="web"), 1, 1, 1, 1) for i, text in enumerate(texts, 1)]
    monkeypatch.setattr(service, "web_retriever", SimpleNamespace(source=None, retrieve=lambda *a, **k: hits))

    class SelectAlternative(FakePlanner):
        def select(self, question, candidates, conversation, budget):
            assert [h.chunk.page for h in candidates] == [1, 2, 3]
            return [(2, candidates[1].chunk.parent_text)]

    action = {"tool": "web_search", "arguments": {"company": "甲公司", "period": "2024",
              "question": "甲公司2024年营业收入", "search_query": "甲公司 2024 年度报告"}}
    planner = SelectAlternative([action])
    result = MultiToolWorkflow(service, planner).graph.invoke(values(service, "甲公司2024年营业收入",
                                                  {"company": "甲公司", "period": "2024"}))["result"]
    assert result.status == "answered" and [s["citation"] for s in result.sources] == [2]
    assert "100亿元" in result.answer and "6072.98" not in result.answer
    assert len(result.trace["tools"][0]["evidence_snapshot"]) == 3


def test_candidates_reserve_room_for_all_six_company_year_pairs(service, monkeypatch):
    from types import SimpleNamespace

    from invest_rag.core.models import Hit

    def retrieve(question, filters, **kwargs):
        return [Hit(replace(service.store.chunks[0], id=f"{filters['company']}{filters['period']}p{i}",
                            company=filters["company"], period=filters["period"], page=i,
                            source_type="web"), 1, 1, 1, 1) for i in range(1, 4)]

    monkeypatch.setattr(service, "web_retriever", SimpleNamespace(source=None, retrieve=retrieve))
    pairs = {(c, p) for c in ["甲公司", "乙公司"] for p in ["2022", "2023", "2024"]}
    actions = [{"tool": "web_search", "arguments": {"company": c, "period": p,
                "question": f"{c}{p}年营业收入", "search_query": f"{c} {p} 年度报告"}} for c, p in sorted(pairs)]
    service.settings = replace(service.settings, agent_max_retrievals=8)
    workflow = MultiToolWorkflow(service, FakePlanner(actions))
    state = values(service, "对比甲公司和乙公司2022年2023年2024年的营业收入趋势",
                   {"company": ["甲公司", "乙公司"], "period": ["2022", "2023", "2024"]})
    prepared = workflow.prepare(state)
    assert prepared["candidates_per_pair"] == 1
    result = workflow.graph.invoke(state, {"recursion_limit": 64})["result"]
    assert result.status == "answered" and len(result.sources) == 6
    assert {(s["chunk"]["company"], s["chunk"]["period"]) for s in result.sources} == pairs


@pytest.mark.parametrize("matching_header", [True, False])
def test_cross_page_unit_is_separately_cited_or_request_refused(service, monkeypatch, matching_header):
    from types import SimpleNamespace

    from invest_rag.core.models import Hit

    original = service.store.chunks[0]
    body = "一、营业收入 100.00 90.00\n"
    current = replace(original, id="amount", doc_id="pdf", page=120, text=body, parent_text=body, source_type="web")
    header = "3、合并利润表\n单位：万元\n项目 2024年度 2023年度\n"
    previous = replace(current, id="header", page=119, text=header, parent_text=header,
                       company="甲公司" if matching_header else "乙公司")
    web = SimpleNamespace(source=None, retrieve=lambda *a, **k: [Hit(current, 1, 1, 1, 1)],
                          indexes={"pdf": SimpleNamespace(store=SimpleNamespace(chunks=[previous, current]))})
    monkeypatch.setattr(service, "web_retriever", web)
    action = {"tool": "web_search", "arguments": {"company": "甲公司", "period": "2024",
              "question": "甲公司2024年营业收入", "search_query": "甲公司 2024 年度报告"}}
    planner = FakePlanner([action])
    result = MultiToolWorkflow(service, planner).graph.invoke(values(service, "甲公司2024年营业收入",
                                                  {"company": "甲公司", "period": "2024"}))["result"]
    if matching_header:
        assert result.status == "answered" and [s["chunk"]["page"] for s in result.sources] == [120, 119]
        assert "数值引文 [1] 对应补充引文 [2]" in result.answer and "单位：万元" in result.answer
        link = next(s for s in result.trace["steps"] if s["step"] == "table_context")["links"][0]
        assert link["reason"] == "adjacent_statement_header" and planner.reflections == 1
        assert link["evidence"]["excerpt"] in previous.parent_text
    else:
        assert result.status == "insufficient_evidence" and result.trace["gate_reason"] == "missing_table_context"
        assert not result.sources and planner.reflections == 0


def test_calculation_number_outside_final_quote_is_rejected(service):
    class PartialQuote(FakePlanner):
        def select(self, question, hits, conversation, budget):
            return [(i, h.chunk.parent_text.split("；")[0]) for i, h in enumerate(hits, 1)]

    original = service.store.chunks[0]
    service.store.chunks[0] = replace(original, text="营业收入为100亿元；其他业务200亿元。",
                                    parent_text="营业收入为100亿元；其他业务200亿元。")
    # 不改变检索索引；该测试只验证已检索原文和最终选摘之间的边界。
    planner = PartialQuote([search("甲公司"), {"tool": "calculator", "arguments": {
        "operation": "subtract", "left": "e1n1", "right": "e1n0"}, "depends_on": ["t1"]}])
    result = MultiToolWorkflow(service, planner).graph.invoke(values(service, "甲公司2024年营业收入差额",
                                                  {"company": "甲公司", "period": "2024"}))["result"]
    assert result.status == "insufficient_evidence" and result.trace["gate_reason"] == "calculation_span_not_quoted"
    assert planner.reflections == 0


@pytest.mark.parametrize("payload", [
    {"tool": "shell", "arguments": {"command": "whoami"}},
    {"tool": "report_search", "arguments": {"company": "甲公司", "period": "2024", "question": "营业收入", "url": "http://127.0.0.1"}},
    {"tool": "report_search", "arguments": {"company": "别家公司", "period": "2024", "question": "营业收入"}},
    {"tool": "report_search", "arguments": {"company": "甲公司", "period": "2023", "question": "营业收入"}},
    {"tool": "report_search", "arguments": {"company": "甲公司", "period": "2024", "question": "营业收入"}, "depends_on": ["t99"]},
])
def test_invalid_tool_or_arguments_never_execute(service, payload):
    registry = ToolRegistry(service, FakePlanner([]))
    state = {"effective": {"company": ["甲公司"], "period": ["2024"]}, "question": "甲公司2024年营业收入", "tool_calls": []}
    with pytest.raises(ValueError):
        registry.validate(payload, state)


def test_two_calls_with_no_new_evidence_stop(service):
    planner = FakePlanner([search("乙公司"), search("乙公司")])
    service.settings = replace(service.settings, dense_threshold=1.1, agent_max_retrievals=8)
    state = values(service, "乙公司2024年营业收入是多少？", {"company": "乙公司", "period": "2024"})
    result = MultiToolWorkflow(service, planner).graph.invoke(state)["result"]
    assert result.status == "insufficient_evidence" and len(result.trace["tools"]) == 2
    assert result.trace["gate_reason"] == "two_calls_without_new_evidence"


def test_company_year_pairs_require_all_requested_combinations(service):
    from invest_rag.core.models import Hit

    workflow = MultiToolWorkflow(service, FakePlanner([]))
    original = service.store.chunks[0]
    state = {"question": "对比甲公司和乙公司2022年2023年2024年的营业收入趋势", "calculations": [],
             "quote_receipts": [], "definitions": [],
             "effective": {"company": ["甲公司", "乙公司"], "period": ["2022", "2023", "2024"]}}
    pairs = [("甲公司", "2022"), ("甲公司", "2023"), ("乙公司", "2024")]
    state["hits"] = [Hit(replace(original, company=c, period=p), 1, 1, 1, 1) for c, p in pairs]
    assert not workflow.sufficient(state)
    pairs += [("乙公司", "2022"), ("乙公司", "2023"), ("甲公司", "2024")]
    state["hits"] = [Hit(replace(original, company=c, period=p), 1, 1, 1, 1) for c, p in pairs]
    assert len(workflow.required_pairs(state["question"], state["effective"])) == 6


def test_explicit_pair_requests_do_not_expand_to_unrequested_cartesian_product():
    expected = {("甲公司", "2023"), ("甲公司", "2024"), ("乙公司", "2024")}
    assert MultiToolWorkflow.required_pairs("对比甲公司2023年和2024年与乙公司2024年营业收入",
        {"company": ["甲公司", "乙公司"], "period": ["2023", "2024"]}) == expected


def test_planner_only_sees_currently_useful_tools(service):
    registry = ToolRegistry(service, FakePlanner([]))
    missing = {"effective": {"company": ["未入库公司"], "period": ["2022"]},
               "question": "未入库公司2022年营业收入是多少", "hits": []}
    assert [t["name"] for t in registry.describe(missing)] == ["web_search"]


def test_refetch_time_alone_is_not_new_quote_evidence(service):
    from invest_rag.core.models import Hit

    class SameQuoteRegistry(ToolRegistry):
        count = 0

        def execute(self, action, arguments, state):
            self.count += 1
            chunk = replace(service.store.chunks[0], company="甲公司", period="2026", source_type="quote")
            return {"hits": [Hit(chunk, 0, 0, 0, 0)], "calculation": None, "glossary": None, "quarantined": [],
                    "quote_receipt": {"code": "600519", "company": "甲公司", "provider_time": "2026-12-01T15:00:00+08:00",
                                      "price": "1481.06", "fetched_at": str(self.count)}}

    quote = {"tool": "quote", "arguments": {"company": "甲公司", "code": "600519"}}
    planner = FakePlanner([quote, quote, quote])
    registry = SameQuoteRegistry(service, planner)
    state = values(service, "甲公司2024年营业收入与当前股价", {"company": "甲公司", "period": "2024"})
    service.settings = replace(service.settings, agent_max_retrievals=8)
    result = MultiToolWorkflow(service, planner, registry).graph.invoke(state)["result"]
    assert result.status == "insufficient_evidence" and result.trace["gate_reason"] == "two_calls_without_new_evidence", result.trace
    assert [t["new_evidence"] for t in result.trace["tools"]][1:] == [0, 0]


def test_reflection_cannot_approve_unknown_source(service):
    planner = FakePlanner([search("甲公司")], {"approved": True, "sources": [999]})
    result = MultiToolWorkflow(service, planner).graph.invoke(values(service, "甲公司2024年营业收入", {"company": "甲公司", "period": "2024"}))["result"]
    assert result.status == "tool_failure" and result.sources == []
    assert any(e["purpose"] == "reflection" and e["validation_failed"] for e in result.trace["agent"]["model_events"])


def test_calculator_converts_units_and_rejects_unbound_numbers():
    catalog = [{"id": "e1n0", "literal": "2", "unit": "亿元", "source": 1},
               {"id": "e2n0", "literal": "10,000", "unit": "万元", "source": 2}]
    assert calculate("subtract", "e1n0", "e2n0", catalog)["value"] == "100000000"
    with pytest.raises(ValueError):
        calculate("subtract", "999", "e2n0", catalog)
    catalog[0]["unit"] = "unknown"
    with pytest.raises(ValueError):
        calculate("add", "e1n0", "e2n0", catalog)


def test_number_catalog_positions_are_real_original_spans(service):
    hits = service.retriever.search("营业收入", {"company": "甲公司", "period": "2024"})[0]
    numbers = number_catalog(hits)
    assert numbers and numbers[0]["literal"] == "100" and numbers[0]["unit"] == "亿元"
    for item in numbers:
        assert hits[item["source"] - 1].chunk.parent_text[item["start"]:item["end"]] == item["literal"]


def test_table_comparison_column_cannot_substitute_previous_year(service):
    from invest_rag.core.models import Hit

    chunk = replace(service.store.chunks[0], period="2024", parent_text=(
        "单位：元\n项目 2024年 2023年 变动比例\n研发投入金额（元） 54,160,964,000.00 39,917,743,000.00 35.68%\n"))
    numbers = number_catalog([Hit(chunk, 1, 1, 1, 1)])
    current = next(n for n in numbers if n["literal"] == "54,160,964,000.00")
    previous = next(n for n in numbers if n["literal"] == "39,917,743,000.00")
    assert current["column_period"] == "2024" and previous["column_period"] == "2023"
    with pytest.raises(ValueError, match="年度"):
        calculate("subtract", previous["id"], current["id"], numbers, ["2024"])


def quote_client(timestamp, name="贵州茅台"):
    fields = [""] * 50
    fields[0], fields[1], fields[2], fields[3], fields[30] = "1", name, "600519", "1481.06", timestamp
    body = ('v_sh600519="' + "~".join(fields) + '";').encode("gb18030")
    def handle(request):
        return httpx.Response(404) if request.url.path == "/robots.txt" else httpx.Response(200, content=body)
    return PublicSourceClient(httpx.Client(transport=httpx.MockTransport(handle)), sleep=lambda _: None,
                              allowed_hosts={"qt.gtimg.cn"})


class VerifiedIssuer:
    def resolve_stock(self, code, company):
        assert code == "600519" and company == "贵州茅台"


def test_quote_is_timestamped_non_report_and_binding_is_verified():
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d%H%M%S")
    source = QuoteSource(VerifiedIssuer(), quote_client(timestamp))
    hit, receipt = source.fetch("贵州茅台", "600519")
    assert hit.chunk.source_type == "quote" and "非报告" in hit.chunk.text and hit.dense_score == 0
    assert receipt["price"] == "1481.06" and receipt["provider_time"].endswith("+08:00")
    source.close()
    with pytest.raises(ValueError):
        QuoteSource(VerifiedIssuer(), quote_client(timestamp, "其他公司")).fetch("贵州茅台", "600519")


def test_stale_quote_rejected():
    with pytest.raises(ValueError, match="过期"):
        QuoteSource(VerifiedIssuer(), quote_client("20000101150000")).fetch("贵州茅台", "600519")


def test_quote_request_agent_matches_robots_policy_agent():
    from invest_rag.data.online import USER_AGENT

    source = QuoteSource(VerifiedIssuer())
    try:
        assert source.client.client.headers["User-Agent"] == USER_AGENT
        assert source.client.allowed_hosts == {"qt.gtimg.cn"}
    finally:
        source.close()


def hanging_tool_worker(connection, settings):
    connection.recv()
    connection.send({"tool_event": {"phase": "start", "id": "t1", "tool": "calculator",
                                  "arguments": {"test_started_monotonic": time.monotonic()}}})
    time.sleep(10)


def test_parent_enforces_individual_tool_timeout(service, monkeypatch):
    monkeypatch.setenv("RAG_LLM_API_KEY", "test-only")
    monkeypatch.setenv("RAG_LLM_MODEL", "test-only")
    # Windows spawn导入耗时不属于工具执行；总墙钟预算由其他用例单独验证。
    service.settings = replace(service.settings, agent_mode="multi", multi_max_seconds=15)
    runner = IsolatedAgentRunner(service, worker_target=hanging_tool_worker)
    started = time.monotonic()
    try:
        result = runner.ask("甲公司2024年营业收入", {"company": "甲公司", "period": "2024"}, "hybrid", "rrf", True, True, None, "")
        assert result.status == "budget_exceeded" and time.monotonic() - started < 16
        assert result.trace["agent"]["error"] == "tool_timeout:calculator" and runner.process is None
        assert result.trace["tools"][0]["tool"] == "calculator"
        tool_started = result.trace["tools"][0]["arguments"]["test_started_monotonic"]
        assert 1 <= time.monotonic() - tool_started < 3
    finally:
        runner.close()


def test_number_catalog_scopes_units_to_current_table_and_row(service):
    from invest_rag.core.models import Hit

    text = "报告期2024年\n单位：万元\n营业收入 100\n单位：元\n成本 50\n毛利率（%） 20.5\n员工 2,024人"
    chunk = replace(service.store.chunks[0], parent_text=text)
    numbers = number_catalog([Hit(chunk, 1, 1, 1, 1)])
    assert [(n["literal"], n["unit"]) for n in numbers] == [
        ("100", "万元"), ("50", "元"), ("20.5", "%"), ("2,024", "人")]
    assert calculate("subtract", "e1n0", "e1n1", numbers)["value"] == "999950"


def test_agent_search_honors_document_type_and_selected_strategy(service, monkeypatch):
    state = values(service, "甲公司2024年营业收入", {})
    state.update(strategy="bm25", effective={"company": ["甲公司"], "period": ["2024"], "doc_type": ["招股书"]},
                 hits=[], tool_calls=[])
    registry = ToolRegistry(service, FakePlanner([]))
    assert not {"report_search", "web_search"} & {t["name"] for t in registry.describe(state)}
    captured = {}
    search = service.retriever.search

    def tracked(question, filters, **options):
        captured.update(options)
        return search(question, filters, **options)

    monkeypatch.setattr(service.retriever, "search", tracked)
    action, arguments = registry.validate({"tool": "report_search", "arguments": {}}, state)
    assert not registry.execute(action, arguments, state)["hits"]
    assert captured["strategy"] == "bm25"
