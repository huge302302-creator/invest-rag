"""P0-B 精排：用确定性替身验证插入位置、顺序改写、失败回退与模型解析；真实模型由 E7 脚本评测。"""

from dataclasses import replace

import pytest
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.indexing.store import IndexStore
from invest_rag.retrieval.rerank import CrossEncoderReranker, NullReranker, resolve_reranker
from invest_rag.retrieval.service import Retriever


class KeywordReranker:
    """把含关键词的候选顶到最前，模拟 Cross-Encoder 的判断。"""

    enabled = True
    name = "fake-keyword"

    def __init__(self, keyword, fail=False):
        self.keyword, self.fail, self.calls = keyword, fail, 0

    def rerank(self, query, passages, top_n):
        self.calls += 1
        if self.fail:
            raise RuntimeError("inference exploded")
        scores = [10.0 if self.keyword in p else 0.1 * i for i, p in enumerate(passages)]
        order = sorted(range(len(passages)), key=lambda i: -scores[i])[:top_n]
        return order, scores, {"enabled": True, "model": self.name, "changed": order != sorted(order), "latency_ms": 0.5}


@pytest.fixture
def built(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_doc(corpus)
    write_doc(corpus, "b", "乙公司", "2023", "营业收入为900亿元，研发投入80亿元。")
    write_doc(corpus, "c", "丙公司", "2024", "营业收入为50亿元。")
    write_doc(corpus, "d", "丁公司", "2024", "营业收入为70亿元。")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=tmp_path / "index", cache_dir=tmp_path / "cache", dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    return settings, encoder, IndexStore.build(settings, encoder, persist=False)


def test_default_is_explicit_no_rerank(built):
    settings, encoder, store = built
    retriever = Retriever(store, encoder, settings)
    hits, _ = retriever.search("营业收入")
    assert retriever.last_rerank == {"enabled": False, "reason": "not_configured"}
    assert all(h.rerank_score is None and h.fused_rank for h in hits)


def test_rerank_reorders_fused_pool_before_gate(built):
    settings, encoder, store = built
    baseline_ids = [h.chunk.id for h in Retriever(store, encoder, settings).search("营业收入")[0]]
    reranker = KeywordReranker("900亿")
    retriever = Retriever(store, encoder, settings, reranker)
    hits, _ = retriever.search("营业收入")
    assert hits[0].chunk.doc_id == "b" and hits[0].rerank_score == 10.0
    # 融合名次保留，便于看精排改了什么；只有确实改动顺序时 changed 才为真。
    assert retriever.last_rerank["changed"] == (baseline_ids[0] != hits[0].chunk.id)
    assert hits[0].fused_rank == baseline_ids.index(hits[0].chunk.id) + 1
    result = RAGService(store, encoder, settings, reranker).ask("营业收入是多少")
    assert result.trace["rerank"]["enabled"] and result.trace["retrieved"][0]["rerank_score"] == 10.0


def test_rerank_failure_keeps_rrf_order_and_records_error(built):
    settings, encoder, store = built
    baseline = [h.chunk.id for h in Retriever(store, encoder, settings).search("营业收入")[0]]
    retriever = Retriever(store, encoder, settings, KeywordReranker("x", fail=True))
    hits, _ = retriever.search("营业收入")
    assert [h.chunk.id for h in hits] == baseline
    assert retriever.last_rerank["reason"].startswith("failed:")


def test_rerank_skipped_when_pool_not_larger_than_top_k(built):
    settings, encoder, store = built
    reranker = KeywordReranker("900亿")
    retriever = Retriever(store, encoder, settings, reranker)
    retriever.search("营业收入", top_k=50)
    assert reranker.calls == 0 and retriever.last_rerank["reason"] == "too_few_candidates"


def test_resolve_reranker_states(tmp_path, monkeypatch):
    settings = Settings()
    monkeypatch.delenv("RAG_RERANKER_MODEL", raising=False)
    assert isinstance(resolve_reranker(settings), NullReranker)
    monkeypatch.setenv("RAG_RERANKER_MODEL", str(tmp_path / "missing-model"))
    missing = resolve_reranker(settings)
    assert isinstance(missing, NullReranker) and missing.reason.startswith("model_not_downloaded")
    monkeypatch.setenv("RAG_RERANKER_MODEL", str(tmp_path))
    ready = resolve_reranker(settings)
    assert isinstance(ready, CrossEncoderReranker) and ready.name == str(tmp_path) and ready._model is None


def test_cross_encoder_orders_by_score_with_fake_model():
    reranker = CrossEncoderReranker("fake")

    class FakeModel:
        def predict(self, pairs, batch_size):
            return [float(len(passage)) for _, passage in pairs]

    reranker._load = lambda: FakeModel()
    passages = ["短", "中等长度", "这是一段很长的文本用来拿到最高分"]
    order, scores, info = reranker.rerank("q", passages, 3)
    assert order == [2, 1, 0] and scores == [1.0, 4.0, 16.0]
    assert info["enabled"] and info["changed"] and info["candidates"] == 3 and "latency_ms" in info


def test_null_reranker_passthrough_shape():
    order, scores, info = NullReranker("x").rerank("q", ["a", "b"], 2)
    assert order == [0, 1] and scores == [0.0, 0.0] and info == {"enabled": False, "reason": "x"}


def test_candidate_trace_matches_reranked_pool_and_clears_on_no_results(built):
    settings, encoder, store = built
    retriever = Retriever(store, encoder, settings, KeywordReranker("900亿"))
    retriever.search("营业收入")
    assert retriever.last_candidates[0] == "b" and retriever.last_rerank["enabled"]
    retriever.search("营业收入", {"company": "不存在"})
    assert retriever.last_candidates == []
    assert retriever.last_rerank == {"enabled": False, "reason": "no_candidates"}
