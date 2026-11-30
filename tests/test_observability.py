"""P2 可观测：trace_id 还原决策路径、指标快照、/health 实际后端、响应契约五要素。"""

from dataclasses import replace

from fastapi.testclient import TestClient

from invest_rag.core.config import Settings
from invest_rag.indexing.store import IndexStore
from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.memory.session import Session
from invest_rag.core.pipeline import RAGService
from test_pipeline import LocalEncoder, write_doc

CONTRACT = {"answer", "citations", "strategy", "gate_reason", "trace_id"}


def build(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_doc(corpus)
    write_doc(corpus, "b", "乙公司", "2023", "营业收入为900亿元，研发投入80亿元。")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=tmp_path / "index", cache_dir=tmp_path / "cache", dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    return RAGService(IndexStore.build(settings, encoder, persist=False), encoder, settings)


def test_trace_records_every_decision_step(tmp_path):
    service = build(tmp_path)
    answered = service.ask("甲公司2024年营业收入是多少")
    steps = [s["step"] for s in answered.trace["steps"]]
    assert answered.trace["trace_id"] and len(answered.trace["trace_id"]) == 12
    assert steps == ["route", "input_guardrails", "retrieval", "gate", "document_guardrails", "coverage_check", "generation"]
    assert all(isinstance(s["ms"], float) and s["ms"] >= 0 for s in answered.trace["steps"])
    assert answered.trace["latency_ms"] == round(sum(s["ms"] for s in answered.trace["steps"]), 1)
    assert answered.trace["route"]["strategy"] == "FACTUAL" and answered.trace["gate_reason"] == "passed"

    refused = service.ask("比亚迪明天股价会涨吗")
    assert [s["step"] for s in refused.trace["steps"]] == ["route", "refused"]
    assert refused.trace["gate_reason"] == "policy" and refused.trace["strategy"] == "REFUSE"

    direct = service.ask("什么是ROE")
    assert direct.trace["steps"][-1]["step"] == "glossary_answer" and direct.trace["retrieval_skipped"] is True

    ids = {service.ask("甲公司2024年营业收入是多少").trace["trace_id"] for _ in range(3)}
    assert len(ids) == 3


def test_same_question_yields_identical_route_decision(tmp_path):
    service = build(tmp_path)
    first, second = service.ask("对比甲公司和乙公司的营业收入"), service.ask("对比甲公司和乙公司的营业收入")
    assert first.trace["route"] == second.trace["route"] and first.trace["filters"] == second.trace["filters"]
    assert first.trace["trace_id"] != second.trace["trace_id"]


def test_metrics_snapshot_counts_and_percentiles(tmp_path):
    service = build(tmp_path)
    for question in ["甲公司2024年营业收入是多少", "比亚迪明天股价会涨吗", "什么是ROE", "华为2024年营业收入是多少"]:
        service.ask(question)
    snapshot = service.metrics.snapshot()
    assert snapshot["ask_total"] == 4 and snapshot["answered"] == 2 and snapshot["refusal_rate"] == 0.5
    assert snapshot["counters"]["route:DIRECT"] == 1 and snapshot["counters"]["gate_reason:policy"] == 1
    assert snapshot["counters"]["gate_reason:no_supported_evidence"] == 1 and snapshot["counters"]["rerank:off"] == 4
    assert snapshot["latency_ms"]["p50"] is not None and snapshot["latency_ms"]["p95"] >= snapshot["latency_ms"]["p50"]
    session = Session()
    service.ask("甲公司2024年营业收入是多少", session=session)
    assert service.metrics.snapshot()["counters"]["with_session"] == 1


def test_health_reports_actual_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_LLM_API_KEY", raising=False)
    monkeypatch.delenv("RAG_RERANKER_MODEL", raising=False)
    service = build(tmp_path)
    backend = service.health()
    assert backend["reranker"]["enabled"] is False and backend["reranker"]["reason"] == "not_configured"
    assert backend["llm_configured"] is False and backend["glossary_terms"] >= 10
    assert backend["index"]["chunks"] == 2


def test_response_contract_has_five_required_fields(tmp_path):
    service = build(tmp_path)
    payload = AnswerResponse.from_answer(service.ask("甲公司2024年营业收入是多少"), "s1").model_dump()
    assert CONTRACT <= set(payload) and payload["session_id"] == "s1"
    citation = payload["citations"][0]
    assert citation["citation"] == 1 and citation["doc_id"] == "a" and citation["company"] == "甲公司"
    assert "营业收入" in citation["excerpt"] and citation["page"] == 5 and citation["source_url"].startswith("https://")
    refused = AnswerResponse.from_answer(service.ask("推荐三只股票")).model_dump()
    assert refused["strategy"] == "REFUSE" and refused["gate_reason"] == "policy" and refused["citations"] == []


def test_api_exposes_health_backend_and_metrics(tmp_path, monkeypatch):
    import invest_rag.interfaces.api as api

    service = build(tmp_path)
    monkeypatch.setattr(api, "load_service", lambda: service)
    with TestClient(api.app) as client:
        backend = client.get("/api/health").json()["backend"]
        assert backend["reranker"]["enabled"] is False and backend["index"]["chunks"] == 2
        before = client.get("/api/metrics").json()["ask_total"]
        data = client.post("/api/ask", json={"question": "甲公司2024年营业收入是多少"}).json()
        assert CONTRACT <= set(data) and data["citations"][0]["chunk_id"]
        assert client.get("/api/metrics").json()["ask_total"] == before + 1
