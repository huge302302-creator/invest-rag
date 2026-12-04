from dataclasses import replace

import pytest
from test_agent_loop import FakeModel, FakeWeb, state, web_hit
from test_agent_loop import service as service
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.agent import AgentWorkflow
from invest_rag.core.config import Settings
from invest_rag.core.models import Chunk, Hit
from invest_rag.generation.context import excerpt
from invest_rag.generation.narrative import validate_paragraphs
from invest_rag.guardrails.faithfulness import sufficiency
from invest_rag.indexing.store import IndexStore
from invest_rag.retrieval.personnel import facts
from invest_rag.retrieval.service import Retriever


@pytest.mark.parametrize("text", ["段大为先生，公司董事。赵旭东先生，公司独立董事。",
    "四、载有董事长签名的2025年年度报告文本原件。",
    "张三先生，现任子公司董事长。", "张三先生，曾任公司董事长。", "张三先生，公司副董事长。",
    "子公司董事长为张三。", "甲科技有限公司董事长为张三。"])
def test_directors_external_roles_and_mentions_cannot_answer_chairman(text):
    assert not sufficiency("甲公司2025年董事长是谁", [text], ["甲公司"])["sufficient"]


@pytest.mark.parametrize("text", ["张三先生，公司董事长，中国科学技术大学博士。",
    "张三女士，现任本公司董事长。", "刘庆\n峰 男 52 董事长 现任\n2009 年 04 月 13 日",
    "张三先生，经济学硕士，现任公司董事长。", "本公司董事长为张三。"])
def test_explicit_current_role_relation_supports_identity(text):
    assert facts(text, "董事长")
    assert sufficiency("甲公司2025年董事长是谁", [text], ["甲公司"])["sufficient"]


def test_retrieval_and_excerpt_prefer_direct_role_over_unrelated_biographies(tmp_path):
    write_doc(tmp_path, "a", "甲公司", "2025", "董事长签字。\n段大为先生，公司董事。赵旭东先生，公司独立董事。")
    body = "背景信息\n" * 150 + "张三先生，公司董事长，现任。\n" + "其他董事履历\n" * 150
    write_doc(tmp_path, "b", "甲公司", "2025", body)
    write_doc(tmp_path, "c", "甲公司", "2024", "李四先生，公司董事长。")
    encoder = LocalEncoder()
    settings = replace(Settings(), corpus_dir=tmp_path)
    retriever = Retriever(IndexStore.build(settings, encoder, persist=False), encoder, settings)
    hits, _ = retriever.search("甲公司2025年董事长是谁")
    assert hits and all(h.chunk.doc_id == "b" for h in hits)
    assert "张三先生，公司董事长" in excerpt("甲公司2025年董事长是谁", hits[0], ["甲公司"])


def test_chairman_question_requires_year_before_model_or_retrieval(service):
    values = state(service, "甲公司董事长是谁")
    values["filters"] = {}
    result = AgentWorkflow(service, FakeModel()).graph.invoke(values)["result"]
    assert result.status == "insufficient_evidence" and "报告年度" in result.answer
    assert result.trace["gate_reason"] == "report_period_required"
    assert result.trace["agent"]["budget"]["llm_calls"] == []


def test_invalid_rewrite_uses_deterministic_search_instead_of_tool_failure(service):
    class InvalidRewrite(FakeModel):
        def rewrite(self, *args):
            raise ValueError("placeholder query")

    service.web_retriever = FakeWeb([web_hit()])
    result = AgentWorkflow(service, InvalidRewrite()).graph.invoke(state(service))["result"]
    assert result.status == "answered"
    assert service.web_retriever.queries[0][-1] is None
    step = next(s for s in result.trace["steps"] if s["step"] == "rewrite_query")
    assert step["fallback"]


@pytest.mark.parametrize("text", ["摘录未包含董事长信息，无法确认。", "董事长为李四。", "刘庆峰曾任董事长。"])
def test_narration_cannot_report_success_without_supported_role_identity(text):
    documents = [{"source": 1, "company": "甲公司", "period": "2025", "quote": "刘庆峰先生，公司董事长。"}]
    with pytest.raises(ValueError):
        validate_paragraphs({"paragraphs": [{"text": text, "sources": [1]}]}, documents, "甲公司2025年董事长是谁")
    answer = validate_paragraphs({"paragraphs": [{"text": "2025年公司董事长为刘庆峰。", "sources": [1]}]},
                                documents, "甲公司2025年董事长是谁")
    assert "刘庆峰" in answer


def test_excerpt_selects_primary_role_not_external_concurrent_appointments():
    text = "其他董事履历\n" * 200 + "刘庆峰先生，公司董事长。现同时担任子公司董事长。\n" + "其他事项\n" * 200
    chunk = Chunk("a", "doc", "年报", text, "甲公司", "2025", "年报", "https://example.org", "a.pdf", parent_text=text)
    quote = excerpt("甲公司2025年董事长是谁", Hit(chunk, 1, 1, 1, 1), ["甲公司"])
    assert "刘庆峰先生，公司董事长" in quote
