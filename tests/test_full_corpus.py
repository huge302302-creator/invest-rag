import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import Settings
from invest_rag.core.models import Chunk
from invest_rag.data.archive import ReportArchive
from invest_rag.data.chunk_evaluation import build_cases
from invest_rag.data.chunking import CANDIDATES, Chunking, split_spans
from invest_rag.data.corpus import archive_pages, load_corpus
from invest_rag.data.online import utc_now
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]}


@pytest.mark.parametrize("spec", CANDIDATES)
def test_chunking_preserves_offsets_coverage_and_token_budget(spec):
    text = "# 财务数据\n" + ("营业收入100万元。\n经营活动产生的现金流量\n净额 200万元\n" * 70)
    spans = list(split_spans(text, spec, CharacterTokenizer()))
    covered = set()
    assert len(spans) > 1
    for start, end, _ in spans:
        assert 0 <= start < end <= len(text)
        covered.update(range(start, end))
        if spec.unit == "tokens":
            assert len(CharacterTokenizer()(text[start:end])["offset_mapping"]) <= spec.size
        else:
            assert end - start <= spec.size
    assert {i for i, char in enumerate(text) if not char.isspace()} <= covered
    assert list(split_spans("   \n", spec, CharacterTokenizer())) == []


def test_token_chunking_requires_compatible_tokenizer():
    with pytest.raises(ValueError, match="tokenizer"):
        list(split_spans("营业收入100元", Chunking("sentence_tokens", 256, 48)))


@pytest.fixture
def full_sources(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_doc(corpus, company="甲公司", period="2025", body="旧摘录，不应重复进入全文索引。")
    archive = ReportArchive(tmp_path / "archive.sqlite")
    archive.initialize()
    for company, year in [("甲公司", "2025"), ("甲公司", "2024"), ("乙公司", "2025")]:
        archive.ingest({"sha256": company + year, "company": company, "period": year,
                        "title": company + year + "年报", "source_url": "https://example.org/report.pdf",
                        "fetched_at": utc_now(), "path": str(tmp_path / "report.pdf"),
                        "pages": [(1, "主要会计数据\n营业收入 100元\n基本每股收益 1.2元"),
                                  (2, "研发投入金额 20元\n这是完整财报的第二页。")]})
    yield replace(Settings(), corpus_dir=corpus, archive_path=archive.path, index_dir=tmp_path / "index")
    archive.close()


def test_complete_reports_replace_overlapping_excerpts(full_sources):
    chunks = load_corpus(full_sources)
    assert len({c.doc_id for c in chunks}) == 3
    assert {(c.company, c.period, c.page) for c in chunks} == {
        (company, year, page) for company, year in [("甲公司", "2025"), ("甲公司", "2024"), ("乙公司", "2025")]
        for page in [1, 2]}
    assert not any("旧摘录" in c.text for c in chunks)
    assert all(c.text == c.parent_text[c.start:c.end] for c in chunks)


def test_full_index_loads_lexical_cache_and_checks_source_without_rechunking(full_sources, monkeypatch):
    from invest_rag.indexing import store as store_module
    from invest_rag.retrieval import service as retrieval_module

    encoder = LocalEncoder()
    store = IndexStore.build(full_sources, encoder)
    assert store.manifest["documents"] == 3 and store.manifest["pages"] == 6
    assert store.lexical and "lexical.json" in store.manifest["files"]
    monkeypatch.setattr(store_module, "load_corpus", lambda *args: pytest.fail("启动不能重复分块"))
    restored = IndexStore.load(full_sources, encoder)
    assert restored.lexical == store.lexical
    original_tokens = retrieval_module.tokens

    def query_tokens(text):
        assert len(text) < 20, "不应重新对全文做 jieba 分词"
        return original_tokens(text)

    monkeypatch.setattr(retrieval_module, "tokens", query_tokens)
    retriever = retrieval_module.Retriever(restored, encoder, full_sources)
    found, _ = retriever.search("营业收入", {"company": "乙公司", "period": "2025"})
    assert found and all(h.chunk.company == "乙公司" for h in found)
    retriever.close()
    with ReportArchive(full_sources.archive_path).connect() as db:
        db.execute("UPDATE pages SET text=text || '修订' WHERE page=1")
    with pytest.raises(ValueError, match="语料发生变化"):
        IndexStore.load(full_sources, encoder)


def test_company_holdout_and_gold_spans_come_from_sources(full_sources):
    pages = archive_pages(full_sources.archive_path)
    cases, sampled = build_cases(pages)
    assert len({c["doc_id"] for c in cases}) == 3
    for company in {c["company"] for c in cases}:
        assert len({c["split"] for c in cases if c["company"] == company}) == 1
    sources = {(p.metadata["doc_id"], p.page): p.text for p in sampled}
    for case in cases:
        for gold in case["gold"]:
            assert sources[case["doc_id"], gold["page"]][gold["start"]:gold["end"]] == gold["quote"]


def test_import_during_build_does_not_publish_mixed_snapshot(full_sources):
    class ChangingEncoder(LocalEncoder):
        def encode(self, texts, query=False):
            with ReportArchive(full_sources.archive_path).connect() as db:
                db.execute("UPDATE pages SET text=text || '构建期间修改' WHERE page=1")
            return super().encode(texts, query)

    with pytest.raises(ValueError, match="构建期间语料发生变化"):
        IndexStore.build(full_sources, ChangingEncoder())
    assert not (full_sources.index_dir / "CURRENT").exists()


def test_corpus_catalog_keeps_archive_page_counts_when_vector_ids_overlap(full_sources):
    from invest_rag.interfaces.api import corpus

    archive = ReportArchive(full_sources.archive_path)
    meta = archive.catalog()["documents"][0]
    chunk = Chunk("x", meta["doc_id"], meta["title"], "原文", meta["company"], meta["period"],
                  "年报", meta["source_url"], "report.pdf", 1)
    state = SimpleNamespace(service=SimpleNamespace(store=SimpleNamespace(chunks=[chunk])), archive=archive)
    result = corpus(SimpleNamespace(app=SimpleNamespace(state=state)))
    row = next(d for d in result["documents"] if d["doc_id"] == meta["doc_id"])
    assert row["pages"] == 2 and result["archive_reports"] == 3
    archive.close()


def test_embedding_batches_resume_without_losing_completed_work(tmp_path):
    encoder = object.__new__(BGEEncoder)
    calls = []

    class FakeModel:
        fail = True

        def encode(self, texts, **kwargs):
            calls.append(list(texts))
            if self.fail and len(calls) == 2:
                raise RuntimeError("interrupted")
            return np.asarray([[len(t), 1.0] for t in texts], dtype="float32")

    encoder.model = FakeModel()
    encoder.cache_dir = tmp_path
    encoder.batch_size = 2
    encoder.compiled = None
    encoder.progress = None
    encoder._forward_lock = threading.Lock()
    texts = ["一", "二二", "三三三", "四四四四", "五五五五五"]
    with pytest.raises(RuntimeError, match="interrupted"):
        encoder.encode(texts)
    assert len(list(tmp_path.glob("*.npy"))) == 2
    encoder.model.fail = False
    vectors = encoder.encode(texts)
    np.testing.assert_array_equal(vectors[:, 0], [len(t) for t in texts])
    before = len(calls)
    np.testing.assert_array_equal(encoder.encode(texts), vectors)
    assert len(calls) == before
