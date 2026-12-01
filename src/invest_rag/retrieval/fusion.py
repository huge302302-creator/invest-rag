"""融合层：BM25 打分 + 双路融合（RRF 或候选子集 min-max 归一化加权）。"""

import numpy as np
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from rank_bm25 import BM25Okapi


def lexical_scores(token_lists, query_tokens):
    return BM25Okapi(token_lists).get_scores(query_tokens)


def bm25_order(bm25, count):
    return [int(i) for i in np.argsort(-bm25, kind="stable")[:count] if bm25[i] > 0]


def fuse(candidates, dense, bm25, d_order, b_order, strategy, fusion, rrf_k):
    """返回 (融合分, 稠密名次, BM25 名次)。名次从 1 开始，未进榜的候选不在字典中。"""
    dr = {i: r + 1 for r, i in enumerate(d_order)}
    br = {i: r + 1 for r, i in enumerate(b_order)}
    if strategy == "hybrid" and fusion == "rrf":
        dense_documents = [Document(page_content=str(i), metadata={"candidate_id": i}) for i in d_order]
        bm25_documents = [Document(page_content=str(i), metadata={"candidate_id": i}) for i in b_order]
        ensemble = EnsembleRetriever(
            retrievers=[RunnableLambda(lambda _: dense_documents), RunnableLambda(lambda _: bm25_documents)],
            weights=[1.0, 1.0], c=rrf_k, id_key="candidate_id",
        )
        merged = ensemble.invoke("precomputed_rankings")
        # 分数保留到Hit/trace；并列项最终仍按稳定chunk ID排序。
        scores = {}
        for document in merged:
            candidate = document.metadata["candidate_id"]
            scores[candidate] = sum(1 / (rrf_k + rank[candidate]) for rank in (dr, br) if candidate in rank)
        return scores, dr, br
    scores = {}
    for i in candidates:
        if strategy == "dense":
            scores[i] = float(dense[i])
        elif strategy == "bm25":
            scores[i] = float(bm25[i])
        else:
            # 明确使用候选子集 min-max 归一化，再做 0.7 / 0.3 融合。
            dn = (dense[i] - dense.min()) / max(float(np.ptp(dense)), 1e-8)
            bn = (bm25[i] - bm25.min()) / max(float(np.ptp(bm25)), 1e-8)
            scores[i] = float(0.7 * dn + 0.3 * bn)
    return scores, dr, br
