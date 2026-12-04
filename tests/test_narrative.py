import copy
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from invest_rag.core.budget import BudgetExceeded, RequestBudget
from invest_rag.core.config import Settings
from invest_rag.core.models import Answer
from invest_rag.generation import narrative
from invest_rag.memory.session import SessionStore

DOCUMENTS = [{"source": 2, "company": "甲公司", "period": "2024", "quote": "营业收入100亿元。研发投入10亿元。"},
             {"source": 5, "company": "乙公司", "period": "2024", "quote": "营业收入80亿元。"}]


def payload(text="甲公司2024年营业收入为100亿元。", refs=None):
    return {"paragraphs": [{"text": text, "sources": refs if refs is not None else [2]}]}


def test_composes_paragraphs_with_actual_citation_ids():
    assert narrative.validate_paragraphs(payload(), DOCUMENTS).endswith("100亿元。 [2]")
    table = [{**DOCUMENTS[0], "quote": "单位：元\n营业收入 100,000.00 90,000.00\n本期比上年增减(%) 11.11"}]
    assert "100,000.00元" in narrative.validate_paragraphs(payload("营业收入为100,000.00元。"), table)
    assert "11.11%" in narrative.validate_paragraphs(payload("比上年增长11.11%。"), table)
    wrapped = [{**DOCUMENTS[0], "quote": "营业收入100万\n元。"}]
    assert "100万元" in narrative.validate_paragraphs(payload("营业收入为100万元。"), wrapped)


def test_quantity_must_match_whole_number_not_numeric_suffix():
    documents = [{**DOCUMENTS[0], "quote": "成本100元。营业收入2100亿元。"}]
    with pytest.raises(ValueError):
        narrative.validate_paragraphs(payload("营业收入100亿元。"), documents)


def test_headcount_uses_the_value_on_the_employee_row():
    documents = [{**DOCUMENTS[0], "quote": "公司研发人员的数量 801\n设备数量 802\n研发投入 900元"}]
    assert "801人" in narrative.validate_paragraphs(payload("公司有801人从事研发。"), documents)
    for invalid in ("802人", "900人", "801万人"):
        with pytest.raises(ValueError):
            narrative.validate_paragraphs(payload("公司研发人员为" + invalid + "。"), documents)


def test_truncated_amount_is_not_a_valid_numeric_literal():
    documents = [{**DOCUMENTS[0], "quote": "营业收入5,203,847,"}]
    with pytest.raises(ValueError):
        narrative.validate_paragraphs(payload("营业收入为5,203,847。"), documents)
    text = "表格说明\n" + "完整文字" * 180 + "\n营业收入5,203,847,"
    assert not narrative.summary_excerpt(text).endswith("5,203,847,")


def test_signed_percentage_decline_and_fullwidth_per_share_unit():
    table = [{**DOCUMENTS[0], "quote": "本期比上期增减(%)\n基本每股收益（元／股） 4.15 5.36 -22.57"}]
    assert "下降22.57%" in narrative.validate_paragraphs(payload("基本每股收益4.15元／股，下降22.57%。"), table)
    for wording in ("增长22.57%", "降至22.57%"):
        with pytest.raises(ValueError):
            narrative.validate_paragraphs(payload("基本每股收益" + wording + "。"), table)


def test_accounting_parentheses_in_change_column():
    docs = [{**DOCUMENTS[0], "quote": "单位：百万元\n项目 2024年 2023年 同比增减 2022年\n"
                                      "营业收入 121,298.8 124,250.9 (2.38%) 122,954.4"}]
    assert "下降2.38%" in narrative.validate_paragraphs(payload("营业收入121,298.8百万元，同比下降2.38%。"), docs)
    with pytest.raises(ValueError):
        narrative.validate_paragraphs(payload("同比增长2.38%。"), docs)


@pytest.mark.parametrize("bad", [payload("营业收入999亿元。"), payload("营业收入100万元。"),
    payload("营业收入100亿元。", [5]), payload(refs=[1]), payload(refs=[True]), payload(refs=[]),
    payload("营业收入一百亿元。"), payload("[5] 营业收入100亿元。"), payload("<script>alert(1)</script>"),
    payload("以万元计，营业收入为100。"), payload("营业收入为999."), {"paragraphs": []}])
def test_rejects_invented_numbers_units_or_references(bad):
    with pytest.raises(ValueError):
        narrative.validate_paragraphs(bad, DOCUMENTS)


def answer():
    return Answer("甲公司2024年营业收入？", "已核对的原文100亿元。", "answered", "llm_extractive", "passed",
                  [{"citation": 2, "chunk": {"company": "甲公司", "period": "2024"},
                    "excerpt": DOCUMENTS[0]["quote"]}])


def test_summary_reuses_budget_and_preserves_original_sources(monkeypatch):
    monkeypatch.setenv("RAG_LLM_API_KEY", "test")
    monkeypatch.setenv("RAG_LLM_MODEL", "test")
    budget = RequestBudget(Settings())

    def invoke(self, messages, budget, purpose, max_output, **kwargs):
        record = budget.reserve(messages, max_output, purpose)
        budget.complete(record, {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20})
        return payload()

    monkeypatch.setattr(narrative.AgentChat, "invoke", invoke)
    result = answer()
    original_sources = copy.deepcopy(result.sources)
    narrative.organize_answer(result, budget)
    assert result.mode == "llm_narrative" and result.answer.startswith("甲公司")
    assert result.sources == original_sources
    assert budget.calls[0]["purpose"] == "answer_composition" and budget.calls[0]["completed"]


@pytest.mark.parametrize("problem", [TimeoutError, ValueError, BudgetExceeded])
def test_composition_failure_keeps_verified_answer(monkeypatch, problem):
    monkeypatch.setenv("RAG_LLM_API_KEY", "test")
    monkeypatch.setenv("RAG_LLM_MODEL", "test")

    def fail(*args, **kwargs):
        raise problem("private provider details")

    monkeypatch.setattr(narrative.AgentChat, "invoke", fail)
    result = answer()
    narrative.organize_answer(result, RequestBudget(Settings()))
    assert result.answer == "已核对的原文100亿元。" and result.mode == "llm_extractive"
    assert result.trace["presentation"]["status"] == "fallback"
    assert "private" not in json.dumps(result.trace)


def test_refusal_and_glossary_do_not_call_model(monkeypatch):
    monkeypatch.setattr(narrative, "summarize", lambda *args: pytest.fail("unexpected LLM call"))
    for result in [Answer("问题", "拒答", "refused", "refusal", ""),
                   Answer("什么是ROE", "术语解释", "answered", "direct", "")]:
        assert narrative.organize_answer(result, RequestBudget(Settings())).answer in {"拒答", "术语解释"}


def test_checked_calculation_ledger_survives_language_composition(monkeypatch):
    monkeypatch.setattr(narrative, "summarize", lambda *args:
                        {"status": "ready", "text": "年度收入对比见引用。 [2]", "notice": ""})
    result = answer()
    result.answer += "\n\n计算结果（派生值，非报告原文）：差额为20亿元。\n计算依据：100−80。"
    narrative.organize_answer(result, RequestBudget(Settings()))
    assert result.answer.startswith("年度收入对比")
    assert "派生值，非报告原文" in result.answer and "计算依据：100−80" in result.answer


def test_search_summary_keeps_fast_search_and_limits_paid_work(monkeypatch):
    from invest_rag.interfaces import api

    calls = []

    def search(*args):
        calls.append(args)
        if args[-1] > 1:
            return {"results": [], "total": 2, "available": True}
        return {"results": [{"company": "甲公司", "period": "2024", "excerpt": "营业收入100亿元。"}],
                "total": 1, "available": True}

    monkeypatch.setattr(api, "load_service", lambda: SimpleNamespace(settings=Settings(), close=lambda: None, agent_runner=None))
    monkeypatch.setattr(api, "make_session_store", SessionStore)
    monkeypatch.setattr(api, "summarize", lambda question, sources, budget:
                        {"status": "ready", "text": "概览 [1]", "sources_seen": sources})
    with TestClient(api.app) as client:
        api.app.state.archive.close()
        api.app.state.archive = SimpleNamespace(search=search, close=lambda: None)
        query = {"question": "营业收入", "company": "甲公司", "period": "2024", "limit": 20}
        assert client.post("/api/search/summary", json=query).json()["status"] == "disabled"
        monkeypatch.setenv("CODESPACE_NAME", "demo-123")
        monkeypatch.setenv("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "app.github.dev")
        forwarded = {"Origin": "https://demo-123-8765.app.github.dev"}
        assert client.post("/api/search/summary", json=query, headers=forwarded).json()["status"] == "disabled"
        other = {"Origin": "https://another-8765.app.github.dev"}
        assert client.post("/api/search/summary", json=query, headers=other).status_code == 403
        monkeypatch.setenv("RAG_ENABLE_LLM", "true")
        assert client.post("/api/search/summary", json=query, headers={"Origin": "https://example.org"}).status_code == 403
        assert client.post("/api/search", json=query).json()["total"] == 1
        summary = client.post("/api/search/summary", json=query).json()
        assert summary["status"] == "ready" and summary["sources_seen"][0]["citation"] == 1
        assert calls[-1][-2:] == (5, 0)
        second = client.post("/api/search/summary", json={**query, "offset": 1}).json()
        assert second["sources_seen"][0]["citation"] == 2 and calls[-1][-1] == 1
        empty = client.post("/api/search/summary", json={**query, "offset": 2}).json()
        assert empty["status"] == "empty" and empty["text"] == ""
        for _ in range(2):
            api.app.state.summary_slots.acquire()
        try:
            assert client.post("/api/search/summary", json=query).json()["status"] == "busy"
            assert client.post("/api/search", json=query).json()["total"] == 1
        finally:
            for _ in range(2):
                api.app.state.summary_slots.release()
