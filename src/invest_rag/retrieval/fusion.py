"""融合层：BM25 打分 + 双路融合（RRF 或候选子集 min-max 归一化加权）。"""

import numpy as np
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
        # 等权 RRF 的定义直接作用于已计算的名次，避免为每次融合构建框架对象。
        scores = {i: sum(1 / (rrf_k + rank[i]) for rank in (dr, br) if i in rank)
                  for i in set(dr) | set(br)}
        return scores, dr, br
    scores = {}
    candidate_ids = list(candidates)
    dense_candidates, bm25_candidates = dense[candidate_ids], bm25[candidate_ids]
    for i in candidates:
        if strategy == "dense":
            scores[i] = float(dense[i])
        elif strategy == "bm25":
            scores[i] = float(bm25[i])
        else:
            # 明确使用候选子集 min-max 归一化，再做 0.7 / 0.3 融合。
            dn = (dense[i] - dense_candidates.min()) / max(float(np.ptp(dense_candidates)), 1e-8)
            bn = (bm25[i] - bm25_candidates.min()) / max(float(np.ptp(bm25_candidates)), 1e-8)
            scores[i] = float(0.7 * dn + 0.3 * bn)
    return scores, dr, br
