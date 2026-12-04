import json
from dataclasses import replace

import pytest
from test_agent_loop import service as service
from test_agent_loop import state, web_hit
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.budget import BudgetExceeded
from invest_rag.core.combined import CombinedAgentWorkflow
from invest_rag.core.config import Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.generation.narrative import organize_answer
from invest_rag.indexing.store import IndexStore


def payload(text="甲公司2024年营业收入为100亿元。", refs=None):
    refs = [1] if refs is None else refs
    return {"sources": refs, "paragraphs": [{"text": text, "sources": refs}]}


class CombinedModel:
    def __init__(self, value=None, error=None):
        self.value = value if value is not None else payload()
        self.error = error
        self.calls = 0

    def invoke(self, messages, budget, purpose, max_output):
        self.calls += 1
        assert purpose == "evidence_and_answer"
        record = budget.reserve(messages, max_output, purpose)
        if self.error:
            raise self.error("provider details")
        budget.complete(record, {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30})
        return self.value


def run(service, model):
    return CombinedAgentWorkflow(service, model).graph.invoke(state(
        service, "甲公司2024年营业收入是多少？", {"company": "甲公司", "period": "2024"}))["result"]


def test_selects_and_composes_in_one_budgeted_call_and_skips_second_composition(service):
    model = CombinedModel()
    result = run(service, model)
    assert result.status == "answered" and result.mode == "llm_narrative"
    assert "100亿元" in result.answer and "[1]" in result.answer
    assert result.sources[0]["excerpt"] in result.sources[0]["chunk"]["parent_text"]
    assert len(result.trace["agent"]["budget"]["llm_calls"]) == 1
    assert result.trace["presentation"]["protocol"] == "combined"
    organize_answer(result, None)  # 已完成的合并结果不能再次调用模型。
    assert model.calls == 1


@pytest.mark.parametrize("value", [payload("营业收入为999亿元。"), payload("营业收入为100万元。"),
    payload(refs=[True]), payload(refs=[99]), {"sources": [1], "paragraphs": []},
    {"sources": [1], "paragraphs": [{"text": "营业收入100亿元。", "sources": [2]}]},
    {"sources": [], "paragraphs": [{"text": "营业收入100亿元。", "sources": [1]}]}])
def test_bad_generation_keeps_checked_excerpts_without_second_model_call(service, value):
    model = CombinedModel(value)
    result = run(service, model)
    assert result.status == "answered" and result.mode == "extractive"
    assert result.trace["presentation"]["status"] == "fallback"
    assert "999" not in result.answer and "100万元" not in result.answer
    assert model.calls == 1
    organize_answer(result, None)
    assert model.calls == 1


def test_explicit_abstention_does_not_turn_into_local_answer(service):
    model = CombinedModel({"sources": [], "paragraphs": []})
    result = run(service, model)
    assert result.status == "insufficient_evidence" and not result.sources and model.calls == 1
    assert result.trace["gate_reason"] == "model_no_evidence"


def test_financial_abstention_with_a_citation_is_not_an_answer(service):
    result = run(service, CombinedModel(payload("无法据此确认全年营业收入。")))
    assert result.status == "insufficient_evidence" and not result.sources


def test_financial_evidence_distinguishes_quarterly_value_and_answer_with_caveat():
    from invest_rag.core.combined import missing_financial_answer

    q = "甲公司2025年营业收入是多少？"
    assert missing_financial_answer(q, [(1, "分季度主要财务指标\n营业收入 120亿元 130亿元")], "营业收入为120亿元。")
    assert not missing_financial_answer(q, [(1, "主要会计数据\n营业收入 450亿元")],
                                        "营业收入为450亿元。无法据此确认明年收入。")


def test_provider_failure_preserves_evidence_and_does_not_retry_model(service):
    model = CombinedModel(error=TimeoutError)
    result = run(service, model)
    assert result.status == "answered" and result.mode == "extractive" and model.calls == 1
    assert "provider details" not in result.answer


def test_budget_exhaustion_is_still_enforced(service):
    model = CombinedModel(error=BudgetExceeded)
    result = run(service, model)
    assert result.status == "budget_exceeded" and model.calls == 1


def test_comparison_cannot_drop_requested_period(tmp_path):
    write_doc(tmp_path, "a", "甲公司", "2024", "营业收入为100亿元。")
    write_doc(tmp_path, "b", "甲公司", "2023", "营业收入为80亿元。")
    settings = replace(Settings(), corpus_dir=tmp_path, dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    service = RAGService(IndexStore.build(settings, encoder, persist=False), encoder, settings)

    class DroppedYear(CombinedModel):
        def invoke(self, messages, budget, purpose, max_output):
            documents = json.loads(messages[1]["content"])["documents"]
            source = next(d["source"] for d in documents if d["period"] == "2024")
            self.value = payload(refs=[source])
            return super().invoke(messages, budget, purpose, max_output)

    model = DroppedYear()
    values = state(service, "对比甲公司2024年与2023年的营业收入", {})
    values["filters"] = {}
    result = CombinedAgentWorkflow(service, model).graph.invoke(values)["result"]
    assert result.status == "insufficient_evidence" and model.calls == 1
    assert result.trace["gate_reason"] in {"subject_not_covered", "pair_not_covered"}


def test_unselected_online_source_remains_available_for_parallel_verification(service):
    first, second = web_hit(), web_hit("营业收入为150亿元。")
    second.chunk.id, second.chunk.doc_id = "other", "other_report"
    values = state(service)
    values.update(supported=[first, second], effective={"company": ["乙公司"], "period": ["2022"]})
    model = CombinedModel(payload("乙公司2022年营业收入为120亿元。"))
    result = CombinedAgentWorkflow(service, model).agent_generation(values)["result"]
    assert result.status == "answered" and model.calls == 1
    assert [s["citation"] for s in result.sources] == [1, 2]
    assert "150" in result.sources[1]["excerpt"]
