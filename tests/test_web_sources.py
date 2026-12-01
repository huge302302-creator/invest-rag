import gzip
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import ROOT, Settings
from invest_rag.core.models import Chunk, Hit
from invest_rag.core.pipeline import RAGService
from invest_rag.data.cninfo import CNInfoSource, matches_annual_report
from invest_rag.data.documents import load_chunks
from invest_rag.data.ingest import ingest_file
from invest_rag.data.online import PublicSourceClient, validate_url
from invest_rag.generation.compose import generate
from invest_rag.indexing.store import IndexStore
from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.observability.trace import Trace
from invest_rag.retrieval.web import WebSearchRetriever


class FakeSource:
    def __init__(self, text):
        self.text, self.events = text, []

    def reports(self, company, period):
        return [{"pages": [(1, self.text)], "title": company + period + "年年度报告",
                 "source_url": "https://static.cninfo.com.cn/finalpage/2023-01-01/123.PDF",
                 "fetched_at": "2026-12-01T00:00:00+00:00", "sha256": "test", "path": Path("test.pdf")}]


def test_robots_disallow_never_contacts_content():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, text="User-agent: *\nDisallow: /blocked\n")

    client = PublicSourceClient(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(ValueError, match="robots"):
        client.get("https://www.cninfo.com.cn/blocked")
    assert calls == ["/robots.txt"]


def test_compressed_response_decoded_once_and_size_is_bounded():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=gzip.compress(b"public" * 100), headers={"content-encoding": "gzip"})

    client = PublicSourceClient(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None)
    assert client.get("https://www.cninfo.com.cn/public").content == b"public" * 100
    with pytest.raises(ValueError, match="大小上限"):
        client.get("https://www.cninfo.com.cn/public", limit=10)


def test_redirect_checked_before_next_host_and_rate_limit():
    calls, pauses = [], []

    def handler(request):
        calls.append(str(request.url))
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nCrawl-delay: 3\n")
        return httpx.Response(302, headers={"location": "http://127.0.0.1/private"})

    client = PublicSourceClient(httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: 0, sleep=pauses.append)
    with pytest.raises(ValueError, match="白名单"):
        client.get("https://www.cninfo.com.cn/public")
    assert len(calls) == 2 and pauses == [3]


def test_robots_unavailable_fails_closed_and_missing_allows():
    for status, permitted in [(503, False), (403, False), (404, True)]:
        def handler(request):
            return httpx.Response(status if request.url.path == "/robots.txt" else 200, content=b"ok")

        client = PublicSourceClient(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None)
        if permitted:
            assert client.get("https://www.cninfo.com.cn/public").content == b"ok"
        else:
            with pytest.raises(ValueError, match="robots"):
                client.get("https://www.cninfo.com.cn/public")
    for url in ["https://www.cninfo.com.cn.evil.org/x", "https://user@www.cninfo.com.cn/x",
                "http://static.cninfo.com.cn/x", "https://www.cninfo.com.cn:123/x"]:
        with pytest.raises(ValueError):
            validate_url(url)


@pytest.mark.parametrize("case", [json.loads(line) for line in (ROOT / "data/eval/web_injection.jsonl").read_text(encoding="utf-8").splitlines()])
def test_whole_external_document_quarantined_before_embedding(case):
    class NeverEncoder:
        def encode(self, *args, **kwargs):
            raise AssertionError("不应编码被隔离的内容")

    retriever = WebSearchRetriever(FakeSource(case["text"]), NeverEncoder(), Settings())
    assert retriever.retrieve("营业收入是多少", {"company": "甲公司", "period": "2024"}) == []
    assert len(retriever.last_trace["quarantined"]) == 1
    assert retriever.last_trace["errors"] == []


def test_strict_web_gate_and_conflicting_numbers_both_visible(tmp_path, monkeypatch):
    write_doc(tmp_path, body="营业收入100亿元。")
    settings = replace(Settings(), corpus_dir=tmp_path)
    encoder = LocalEncoder()
    store = IndexStore.build(settings, encoder, persist=False)
    service = RAGService(store, encoder, settings)
    report = store.chunks[0]
    web = replace(report, id="web", doc_id="web", text="营业收入120亿元。", parent_text="营业收入120亿元。",
                  source_type="web", fetched_at="2026-12-01T00:00:00+00:00")
    candidates = [Hit(report, 1, .50, 1, .46), Hit(web, 1, .50, 1, .46)]
    state = {"hits": candidates, "use_gate": True, "trace": Trace()}
    assert service.workflow.gate(state)["supported"] == [candidates[0]]
    state["use_gate"] = False
    assert service.workflow.gate(state)["supported"] == [candidates[0]]
    candidates[1].dense_score, candidates[1].coverage = .9, 1
    selected = service.workflow.gate(state)["supported"]
    answer, _, _, _ = generate("甲公司2024年营业收入", selected, ["甲公司"])
    assert "100亿元" in answer and "120亿元" in answer and "2026-12-01T00:00:00+00:00" in answer
    assert "不自动取舍" in answer
    monkeypatch.setenv("RAG_LLM_API_KEY", "test-only")
    monkeypatch.setenv("RAG_LLM_MODEL", "test-only")
    monkeypatch.setattr("invest_rag.generation.compose.select_evidence",
                        lambda **_: ([(1, report.parent_text)], "llm_extractive", ""))
    answer, _, _, _ = generate("甲公司2024年营业收入", selected, ["甲公司"], enable_llm=True)
    assert "100亿元" in answer and "120亿元" in answer


def test_ingested_timestamp_survives_build_and_citation(tmp_path):
    path = tmp_path / "source.txt"
    path.write_text("营业收入100亿元。", encoding="utf-8")
    target = tmp_path / "corpus"
    ingest_file(path, target, "甲公司", "2024", "年报", "https://example.com/source", fetched_at="2026-12-01T00:00:00+00:00")
    chunk = load_chunks(target)[0]
    assert chunk.fetched_at == "2026-12-01T00:00:00+00:00" and chunk.source_type == "report"
    assert "fetched_at" in chunk.to_dict()
    settings = replace(Settings(), corpus_dir=target, dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    answer = RAGService(IndexStore.build(settings, encoder, persist=False), encoder, settings).ask("甲公司2024年营业收入")
    citation = AnswerResponse.from_answer(answer).citations[0]
    assert citation.fetched_at == chunk.fetched_at and citation.source_type == "report"
    assert "fetched_at" not in replace(chunk, fetched_at=None).to_dict()


def test_offline_cache_missing_is_not_silent_empty_result(tmp_path):
    with pytest.raises(FileNotFoundError):
        CNInfoSource(tmp_path, offline=True).reports("甲公司", "2024")


def test_annual_period_does_not_accept_interim_or_summary():
    for title in ["甲公司2022年半年度报告", "甲公司2022年年度报告摘要", "甲公司2023年年度报告",
                  "甲公司：关于召开2022年年度报告网上说明会的公告", "甲公司：2022年年度报告更正公告"]:
        assert not matches_annual_report(title, "甲公司", "甲公司", "2022")
    assert matches_annual_report("甲公司：2022 年年度报告（修订版）", "甲公司", "甲公司", "2022")


def test_external_failure_preserves_local_answer(tmp_path):
    class BrokenSource:
        events = []

        def reports(self, *args):
            raise httpx.ConnectError("offline")

    write_doc(tmp_path)
    settings = replace(Settings(), corpus_dir=tmp_path)
    encoder = LocalEncoder()
    service = RAGService(IndexStore.build(settings, encoder, persist=False), encoder, settings)
    service.web_retriever = WebSearchRetriever(BrokenSource(), encoder, settings)
    result = service.ask("甲公司2024年营业收入")
    assert result.status == "answered" and "100" in result.answer
    assert result.trace["web"]["errors"][0]["error"] == "ConnectError"
    assert "web_retrieval" in [s["step"] for s in result.trace["steps"]]


def test_legacy_chunk_fingerprint_shape():
    chunk = Chunk("id", "doc", "title", "text", "company", "2024", "年报", "https://example.com", "file")
    assert "source_type" not in chunk.to_dict() and "fetched_at" not in chunk.to_dict()
