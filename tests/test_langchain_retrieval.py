from dataclasses import replace

import numpy as np
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import Settings
from invest_rag.indexing.store import IndexStore
from invest_rag.indexing.vectorstore import ScopedFAISS
from invest_rag.retrieval.fusion import fuse


def test_vectorstore_prefilter_can_find_subject_outside_full_top_k(tmp_path):
    write_doc(tmp_path, "a", "甲公司", "2024", "营业收入100亿元。")
    write_doc(tmp_path, "b", "乙公司", "2024", "研发投入20亿元。")
    encoder = LocalEncoder()
    settings = replace(Settings(), corpus_dir=tmp_path)
    store = IndexStore.build(settings, encoder, persist=False)
    vectorstore = ScopedFAISS(store, encoder)
    query = store.vectors[0]
    hits = vectorstore.similarity_search_with_score_by_vector(query, k=1, filter={"company": "乙公司"}, fetch_k=1)
    assert len(hits) == 1 and hits[0][0].metadata["company"] == "乙公司"
    documents = vectorstore.as_retriever(search_kwargs={"k": 1, "filter": {"company": "乙公司"}}).invoke("营业收入")
    assert len(documents) == 1 and documents[0].metadata["company"] == "乙公司"


def test_ensemble_preserves_score_scale_candidate_identity_and_empty_sparse():
    dense = np.array([0.9, 0.8, 0.1])
    bm25 = np.array([1.0, 2.0, 0.0])
    scores, dr, br = fuse({0, 1}, dense, bm25, [0, 1], [1, 0], "hybrid", "rrf", 60)
    assert scores[0] == scores[1] == 1 / 61 + 1 / 62
    assert dr == {0: 1, 1: 2} and br == {1: 1, 0: 2}
    scores, _, br = fuse({0, 1}, dense, bm25, [0, 1], [], "hybrid", "rrf", 60)
    assert scores == {0: 1 / 61, 1: 1 / 62} and br == {}
