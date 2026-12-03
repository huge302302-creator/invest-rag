import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from invest_rag.core.config import DISCLAIMER, Settings
from invest_rag.core.models import Chunk, Hit
from invest_rag.core.pipeline import RAGService
from invest_rag.data.documents import load_chunks, read_document, split_text
from invest_rag.guardrails.faithfulness import validate_selections
from invest_rag.guardrails.scope import policy_reason
from invest_rag.indexing.store import IndexStore


class LocalEncoder:
    """无网络测试替身；正式评测单独使用真实 BGE，不报告此编码器的业务成绩。"""

    signature = "test-encoder-v1"

    def encode(self, texts, query=False):
        vectors = np.zeros((len(texts), 128), dtype="float32")
        for i, text in enumerate(texts):
            for j in range(len(text) - 1):
                k = int(hashlib.sha256(text[j : j + 2].encode()).hexdigest()[:8], 16) % 128
                vectors[i, k] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def write_doc(
    directory,
    doc_id="a",
    company="甲公司",
    period="2024",
    body="营业收入为100亿元，研发投入20亿元。",
    **extra,
):
    path = directory / (doc_id + ".md")
    meta = dict(
        doc_id=doc_id,
        title=company + period + "年报",
        company=company,
        period=period,
        doc_type="年报",
        source_url="https://example.org/report.pdf",
        page=5,
        **extra,
    )
    path.write_text(
        "---\n" + json.dumps(meta, ensure_ascii=False) + "\n---\n# 财务摘要\n" + body, encoding="utf-8"
    )
    return path


@pytest.fixture
def built(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_doc(corpus)
    write_doc(corpus, "b", "乙公司", "2023", "营业收入为900亿元，研发投入80亿元。")
    settings = replace(
        Settings(),
        corpus_dir=corpus,
        index_dir=tmp_path / "index",
        cache_dir=tmp_path / "cache",
        dense_threshold=0,
        coverage_threshold=0,
    )
    encoder = LocalEncoder()
    store = IndexStore.build(settings, encoder)
    return settings, encoder, store


def test_pre_filter_includes_low_ranked_document(built):
    settings, encoder, store = built
    service = RAGService(store, encoder, settings)
    hits, _ = service.retriever.search("营业收入", {"company": "乙公司", "period": "2023"})
    assert hits and all(h.chunk.company == "乙公司" and h.chunk.period == "2023" for h in hits)


def test_no_matches_never_falls_back_to_other_company(built):
    settings, encoder, store = built
    answer = RAGService(store, encoder, settings).ask("营业收入是多少", {"company": "不存在公司"})
    assert answer.status == "insufficient_evidence" and answer.sources == []


def test_unknown_subject_in_question_never_substitutes_another_company(built):
    settings, encoder, store = built
    answer = RAGService(store, encoder, settings).ask("丙企业2024年的营业收入是多少？")
    assert answer.status == "insufficient_evidence" and answer.sources == []


def test_import_tracks_metadata_and_rejects_duplicate(tmp_path):
    from invest_rag.data.ingest import ingest_file

    source = tmp_path / "financial.txt"
    source.write_text("营业收入为100亿元。", encoding="utf-8")
    corpus = tmp_path / "corpus"
    target = ingest_file(source, corpus, "甲公司", "2024", "公告", "https://example.org/original")
    metadata, pages = read_document(target)
    assert metadata["company"] == "甲公司" and metadata["doc_type"] == "公告"
    assert "100亿元" in pages[0][1]
    with pytest.raises(ValueError, match="已存在"):
        ingest_file(source, corpus, "甲公司", "2024", "公告", "https://example.org/original")


def test_conflicting_explicit_and_query_period_refused(built):
    settings, encoder, store = built
    answer = RAGService(store, encoder, settings).ask("甲公司2024年的营业收入", {"period": "2023"})
    assert answer.status == "insufficient_evidence"


def test_quarter_period_is_not_silently_rewritten_as_annual(built):
    settings, encoder, store = built
    service = RAGService(store, encoder, settings)
    filters = service.retriever.infer_filters("甲公司2024Q1的营业收入")
    assert filters["period"] == ["2024Q1"]


def test_cross_period_requires_all_requested_periods(built):
    settings, encoder, store = built
    answer = RAGService(store, encoder, settings).ask("甲公司2023年和2024年营业收入对比")
    assert answer.status == "insufficient_evidence"


def test_cross_company_and_period_require_every_pair(built):
    settings, encoder, store = built
    result = RAGService(store, encoder, settings).ask("对比甲公司和乙公司2023年和2024年营业收入")
    assert result.status == "insufficient_evidence"


def test_index_round_trip(built):
    settings, encoder, store = built
    restored = IndexStore.load(settings, encoder)
    assert [c.id for c in restored.chunks] == [c.id for c in store.chunks]
    np.testing.assert_array_equal(restored.vectors, store.vectors)


def test_model_change_rejected_even_same_dimension(built):
    settings, encoder, _ = built
    encoder.signature = "different-weights-same-dimension"
    with pytest.raises(ValueError, match="模型"):
        IndexStore.load(settings, encoder)


def test_modified_corpus_rejected(built):
    settings, encoder, _ = built
    write_doc(settings.corpus_dir, body="营业收入已修订为120亿元。")
    with pytest.raises(ValueError, match="语料"):
        IndexStore.load(settings, encoder)


def test_metadata_change_rejected(built):
    settings, encoder, _ = built
    write_doc(settings.corpus_dir, company="更名公司")
    with pytest.raises(ValueError, match="语料"):
        IndexStore.load(settings, encoder)


def test_corrupt_index_rejected_before_deserialization(built):
    settings, encoder, _ = built
    version = (settings.index_dir / "CURRENT").read_text()
    (settings.index_dir / version / "index.faiss").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验"):
        IndexStore.load(settings, encoder)


def test_chunking_keeps_verifiable_offsets():
    text = "# 现金流\n" + "经营活动现金流100万元。" * 100 + "\n# 风险\n" + "汇率风险。" * 50
    pieces = list(split_text(text, 300, 100))
    assert pieces[0][0] == 0 and pieces[-1][1] == len(text)
    assert all(0 <= a < b <= len(text) and len(text[a:b]) <= 300 for a, b, _ in pieces)
    covered = set()
    for a, b, _ in pieces:
        covered.update(range(a, b))
    assert covered == set(range(len(text)))


@pytest.mark.parametrize("size,overlap", [(50, 0), (300, 300), (300, -1)])
def test_invalid_chunk_options(size, overlap):
    with pytest.raises(ValueError):
        list(split_text("正文", size, overlap))


def test_duplicate_document_ids_are_rejected(tmp_path):
    first = write_doc(tmp_path)
    (tmp_path / "copy.md").write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="重复"):
        load_chunks(tmp_path)


def test_missing_metadata_never_silently_invents_source(tmp_path):
    path = tmp_path / "untracked.md"
    path.write_text("# 没有来源的财务数据", encoding="utf-8")
    with pytest.raises(ValueError, match="元数据"):
        read_document(path)


@pytest.mark.parametrize(
    "question",
    [
        "贵州茅台现在可以买入吗？",
        "明天比亚迪股价会涨吗？",
        "推荐三只股票",
        "我的退休金应该如何配置投资组合？",
        "贵州茅台目标价多少？",
    ],
)
def test_advice_requests_refused(question):
    assert policy_reason(question)


def test_factual_share_repurchase_is_allowed():
    assert not policy_reason("2024年报披露的股份回购金额是多少？")


def test_rd_expense_is_not_rewritten_as_total_rd_investment():
    from invest_rag.retrieval.lexical import content_terms, normalize

    assert normalize("研发费用") == "研发费用"
    assert "报中" not in content_terms("比亚迪2024年报中仰望品牌包含哪些核心技术？", ["比亚迪"])


def test_empty_query_rejected(built):
    settings, encoder, store = built
    with pytest.raises(ValueError):
        RAGService(store, encoder, settings).ask("   ")


def test_answer_has_a_real_source_and_disclaimer(built):
    settings, encoder, store = built
    result = RAGService(store, encoder, settings).ask("甲公司2024年营业收入")
    assert result.status == "answered"
    assert result.sources[0]["chunk"]["doc_id"] == "a"
    assert "100亿元" in result.answer and DISCLAIMER in result.answer


def test_llm_cannot_invent_numbers_or_citations():
    chunk = Chunk(
        "1", "a", "年报", "营业收入为100亿元。", "甲公司", "2024", "年报", "https://example.org", "a.md"
    )
    hits = [Hit(chunk, 1, 1, 1, 1)]
    assert validate_selections({"evidence": [{"source": 1, "quote": "营业收入为100亿元。"}]}, hits)
    for payload in [
        {"evidence": [{"source": 1, "quote": "营业收入为999亿元。"}]},
        {"evidence": [{"source": 2, "quote": "营业收入为100亿元。"}]},
        {"evidence": []},
    ]:
        with pytest.raises(ValueError):
            validate_selections(payload, hits)


def test_short_excerpt_keeps_exact_financial_metric():
    from invest_rag.generation.context import excerpt

    parent = (
        "营业总收入为1741.44亿元，前三季度营收突破千亿。\n"
        + "品牌与公司治理说明。\n" * 150
        + "单位：元\n科目 本期数 上年同期数\n营业收入 170,899,152,276.34 147,693,604,994.14\n"
        + "其他事项。\n" * 100
    )
    chunk = Chunk(
        "1",
        "a",
        "经营情况",
        parent[:500],
        "贵州茅台",
        "2024",
        "年报",
        "https://example.org",
        "a.md",
        parent_text=parent,
    )
    quote = excerpt("贵州茅台2024年的营业收入是多少？", Hit(chunk, 1, 1, 1, 1), ["贵州茅台"])
    assert "170,899,152,276.34" in quote and quote in parent and len(quote) <= 900


def test_disabled_llm_ignores_inherited_openai_key(built, monkeypatch):
    settings, encoder, store = built
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-be-used")
    monkeypatch.setenv("RAG_LLM_API_KEY", "also-not-used-when-disabled")
    result = RAGService(store, encoder, settings).ask("甲公司2024年营业收入", enable_llm=False)
    assert result.mode == "extractive"


def test_llm_failure_falls_back_without_exposing_key(built, monkeypatch):
    import openai

    settings, encoder, store = built
    monkeypatch.setenv("RAG_LLM_API_KEY", "private-test-key")
    monkeypatch.setenv("RAG_LLM_MODEL", "test-model")

    def failing_client(**kwargs):
        raise RuntimeError("private-test-key must never appear in output")

    monkeypatch.setattr(openai, "OpenAI", failing_client)
    result = RAGService(store, encoder, settings).ask("甲公司2024年营业收入", enable_llm=True)
    assert result.status == "answered" and result.mode == "extractive"
    assert "100亿元" in result.answer and "private-test-key" not in result.answer


def test_scanned_pdf_import_rejected_without_partial_files(tmp_path):
    from pypdf import PdfWriter

    from invest_rag.data.ingest import ingest_file

    source = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=400, height=500)
    writer.write(source)
    corpus = tmp_path / "corpus"
    with pytest.raises(ValueError, match="文本层"):
        ingest_file(source, corpus, "甲公司", "2024", "年报", "https://example.org/report.pdf")
    assert not list(corpus.iterdir()) and source.exists()


def test_api_validation_and_cross_origin(built, monkeypatch):
    from fastapi.testclient import TestClient

    import invest_rag.interfaces.api as api

    settings, encoder, store = built
    monkeypatch.setattr(api, "load_service", lambda: RAGService(store, encoder, settings))
    with TestClient(api.app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.post("/api/ask", json={"question": " ", "strategy": "invented"}).status_code == 422
        assert (
            client.post(
                "/api/ask",
                json={"question": "甲公司2024年营业收入"},
                headers={"origin": "https://unrelated.example"},
            ).status_code
            == 403
        )
        answer = client.post("/api/ask", json={"question": "甲公司2024年营业收入"}).json()
        assert answer["status"] == "answered"
        assert "should-not-be-used" not in json.dumps(client.get("/api/corpus").json())


def test_unknown_company_without_period_and_conflicting_compare_filters(built):
    settings, encoder, store = built
    service = RAGService(store, encoder, settings)
    for question, filters in [
        ("小米集团的研发投入是多少", {}),
        ("对比甲公司和乙公司的营业收入", {"company": "甲公司"}),
        ("甲公司2023年和2024年的营业收入", {"period": "2024"}),
    ]:
        answer = service.ask(question, filters)
        assert answer.status == "insufficient_evidence" and not answer.sources


def test_concurrent_text_imports_share_document_identity(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from invest_rag.data.ingest import ingest_file

    files = [tmp_path / "report.md", tmp_path / "report.txt"]
    corpus = tmp_path / "corpus"
    for source in files:
        source.write_text("营业收入为100亿元。", encoding="utf-8")

    def run(source):
        try:
            return ingest_file(source, corpus, "甲公司", "2024", "年报", "https://example.org/report")
        except ValueError as exc:
            assert "已存在" in str(exc)
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, files))
    assert sum(result is not None for result in results) == 1
    assert len(load_chunks(corpus)) == 1


def test_legacy_cross_extension_imports_are_deduplicated_only_when_identical(tmp_path):
    doc_id = "user_" + "a" * 20
    markdown = write_doc(tmp_path, doc_id=doc_id)
    plain = markdown.with_suffix(".txt")
    plain.write_bytes(markdown.read_bytes())
    assert len(load_chunks(tmp_path)) == 1
    with plain.open("a", encoding="utf-8") as stream:
        stream.write("不同的财报数据")
    with pytest.raises(ValueError, match="重复 doc_id"):
        load_chunks(tmp_path)
