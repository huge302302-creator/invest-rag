import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import faiss
import numpy as np
import pytest
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import Settings
from invest_rag.indexing.store import IndexStore
from invest_rag.indexing.vectorstore import ScopedFAISS
from invest_rag.retrieval.fusion import fuse
from invest_rag.retrieval.service import Retriever


@pytest.fixture
def hnsw_store(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, company, year in [("a", "甲公司", "2025"), ("b", "乙公司", "2025"), ("c", "乙公司", "2024")]:
        write_doc(corpus, name, company, year, "营业收入100亿元。研发投入20亿元。")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=tmp_path / "index")
    encoder = LocalEncoder()
    return settings, encoder, IndexStore.build(settings, encoder)


def test_persisted_hnsw_is_reused_for_loading_and_scoped_search(hnsw_store, monkeypatch):
    settings, encoder, store = hnsw_store

    def no_add(*args, **kwargs):
        raise AssertionError("加载或查询时不应重新构建图")

    monkeypatch.setattr(faiss.IndexHNSWFlat, "add", no_add)
    restored = IndexStore.load(settings, encoder)
    assert isinstance(restored.faiss, faiss.IndexHNSWFlat)
    assert restored.faiss.metric_type == faiss.METRIC_INNER_PRODUCT
    vectorstore = ScopedFAISS(restored, encoder)
    graph = vectorstore.index
    for _ in range(2):
        hits = vectorstore.similarity_search_with_score_by_vector(
            store.vectors[0], k=20, filter={"company": "乙公司", "period": "2024"}, fetch_k=1)
        assert len(hits) == 1
        assert hits[0][0].metadata["company"] == "乙公司" and hits[0][0].metadata["period"] == "2024"
    assert vectorstore.index is graph
    assert vectorstore.similarity_search_with_score_by_vector(store.vectors[0], filter={"company": "无此公司"}) == []


def test_hnsw_query_parameters_are_isolated_between_threads(hnsw_store):
    _, encoder, store = hnsw_store
    vectorstore = ScopedFAISS(store, encoder)
    before = store.faiss.hnsw.efSearch

    def search(i):
        company = "甲公司" if i % 2 else "乙公司"
        rows = vectorstore.similarity_search_with_score_by_vector(store.vectors[0], k=1, filter={"company": company})
        assert rows and all(doc.metadata["company"] == company for doc, _ in rows)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(search, range(24)))
    assert store.faiss.hnsw.efSearch == before


def test_ef_search_can_change_without_rebuilding_graph(hnsw_store):
    settings, encoder, _ = hnsw_store
    restored = IndexStore.load(replace(settings, hnsw_ef_search=256), encoder)
    assert restored.faiss.hnsw.efSearch == 256
    assert restored.manifest["index"]["ef_search"] == 256
    with pytest.raises(ValueError, match="重新 build"):
        IndexStore.load(replace(settings, hnsw_m=16), encoder)


def test_legacy_flat_index_requires_explicit_rebuild(hnsw_store):
    settings, encoder, _ = hnsw_store
    target = settings.index_dir / (settings.index_dir / "CURRENT").read_text()
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("index")
    manifest["schema"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="HNSW.*重新 build"):
        IndexStore.load(settings, encoder)


def test_flat_binary_cannot_masquerade_as_hnsw(hnsw_store):
    settings, encoder, store = hnsw_store
    target = settings.index_dir / (settings.index_dir / "CURRENT").read_text()
    index_path = target / "index.faiss"
    flat = faiss.IndexFlatIP(store.vectors.shape[1])
    flat.add(store.vectors)
    faiss.write_index(flat, str(index_path))
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["index.faiss"] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="HNSW"):
        IndexStore.load(settings, encoder)


def test_hybrid_scoring_only_reads_candidate_vectors(hnsw_store):
    settings, encoder, store = hnsw_store
    vectors = store.vectors

    class CandidateVectors:
        def __getitem__(self, key):
            assert isinstance(key, (int, np.integer)), "不应提取整个过滤集合并穷举向量打分"
            return vectors[key]

    store.vectors = CandidateVectors()
    retriever = Retriever(store, encoder, settings)
    hits, _ = retriever.search("营业收入", {"company": "乙公司"})
    assert hits and all(hit.chunk.company == "乙公司" for hit in hits)
    qvector = encoder.encode(["乙公司 营业收入"], query=True)[0]
    for hit in hits:
        row = next(i for i, chunk in enumerate(store.chunks) if chunk.id == hit.chunk.id)
        assert hit.dense_score == pytest.approx(float(vectors[row] @ qvector), abs=1e-6)


def test_weighted_fusion_ignores_scores_outside_ann_and_bm25_candidates():
    scores, _, _ = fuse({0, 1}, np.array([0.9, 0.8, -100.0]), np.array([1.0, 2.0, 100.0]),
                        [0, 1], [1, 0], "hybrid", "weighted", 60)
    assert scores == pytest.approx({0: 0.7, 1: 0.3})


@pytest.mark.parametrize("kwargs", [{"hnsw_m": 1}, {"hnsw_ef_construction": 16}, {"hnsw_ef_search": 0}])
def test_invalid_hnsw_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError, match="HNSW"):
        replace(Settings(), **kwargs)
