import logging
import re

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from .models import Hit
from .rerank import NullReranker
from .router import mentioned_companies, mentioned_periods

jieba.setLogLevel(logging.ERROR)
STOP = {"中", "包含", "介绍", "告诉", "我们"} | set(
    "的 了 是 在 和 与 及 为 对 请 问 多少 什么 如何 有 哪些 怎么 一下 说明 分别 是否 可以 进行 只 看 根据 报告 年报 年度 公司 股份 有限 有限公司 全文 情况 相关 截至 其中 年 元 亿元 万元 人民币 那 呢 吗 啊 吧 呀".split()
)
ALIASES = {
    "营收": "营业收入",
    "营业额": "营业收入",
    "归母净利润": "归属于上市公司股东的净利润",
    "ROE": "净资产收益率",
    "EPS": "每股收益",
}
COMPARE_FILLER = set(
    "对比 比较 相比 相较 差异 区别 哪个 哪只 哪家 更多 更少 更大 更小 更高 更低 分别 变化 趋势 同比 环比 有多 "
    "哪 个 更 多 大 小 高 低 有".split()
)


def normalize(text):
    for a, b in ALIASES.items():
        text = text.replace(a, b)
    return text.lower()


def tokens(text):
    return [
        t
        for t in jieba.lcut(normalize(text))
        if t.strip() and re.search(r"[\w\u4e00-\u9fff]", t) and t not in STOP
    ]


def content_terms(query, companies=()):
    query = normalize(query)
    for c in sorted(companies, key=len, reverse=True):
        query = query.replace(c, "")
    query = re.sub(r"20\d{2}", "", query)
    # 比较句式词不承载指标信息，不计入覆盖率，否则“哪个更多/相比变化”会把门控分拉低。
    return set(tokens(query)) - COMPARE_FILLER


def coverage(query, text, companies=()):
    terms = content_terms(query, companies)
    target = normalize(text)
    return sum(term in target for term in terms) / len(terms) if terms else 0.0


def passage_text(chunk):
    """精排输入：命中的子块本身（父文档太长，512 token 截断后反而丢失命中位置）。"""
    return f"{chunk.company} {chunk.period} {chunk.title} {chunk.section}\n{chunk.text}"


def near_duplicate(a, b):
    if a.id == b.id or a.text.strip() == b.text.strip():
        return True
    if a.doc_id == b.doc_id and a.page == b.page:
        common = max(0, min(a.end, b.end) - max(a.start, b.start))
        if common / max(1, min(a.end - a.start, b.end - b.start)) >= 0.3:
            return True
    at, bt = set(tokens(a.text)), set(tokens(b.text))
    return len(at & bt) / max(1, len(at | bt)) >= 0.87


class Retriever:
    def __init__(self, store, encoder, settings, reranker=None):
        self.store, self.encoder, self.settings = store, encoder, settings
        self.reranker = reranker if reranker is not None else NullReranker()
        self.last_rerank = {"enabled": False, "reason": "not_called"}
        self.companies = sorted({c.company for c in store.chunks})
        self.lexical = [tokens(f"{c.company} {c.period} {c.title} {c.text}") for c in store.chunks]

    def infer_filters(self, query, explicit=None):
        filters = dict(explicit or {})
        for key in filters:
            if key not in {"company", "period", "doc_type"}:
                raise ValueError(f"不支持的过滤字段：{key}")
        mentioned = mentioned_companies(query, self.companies)
        # 年份前的显式主体也参与约束，避免把“未入库公司的营收”回答成另一家公司。
        # 这是有限规则解析；不能解析的复杂指代仍依赖界面显式公司过滤。
        for prefix in re.findall(r"([A-Za-z\u4e00-\u9fff]{2,30})(?=20\d{2}年)", query):
            remaining = prefix
            for name in sorted([*self.companies, "茅台"], key=len, reverse=True):
                remaining = remaining.replace(name, "")
            remaining = re.sub(
                r"请告诉我|请问|告诉我|查一下|查询|对比|比较|只看|仅看|只限|仅限|限定|只考虑|只查|仅查|根据|关于|年报|报告|以及|和|与|及|的|请",
                "",
                remaining,
            )
            if len(remaining) >= 2 and remaining not in {
                "营业收入",
                "基本每股收益",
                "研发投入",
                "经营现金流",
                "财务指标",
            }:
                mentioned.append(remaining)
        years = mentioned_periods(query)
        for key, inferred in [("company", mentioned), ("period", years)]:
            if not inferred:
                continue
            if key in filters:
                requested = filters[key] if isinstance(filters[key], list) else [filters[key]]
                filters[key] = [v for v in inferred if v in requested]
            else:
                filters[key] = inferred
        return filters

    def search(self, query, filters=None, strategy="hybrid", fusion="rrf", diversify=True, top_k=None):
        if strategy not in {"hybrid", "dense", "bm25"} or fusion not in {"rrf", "weighted"}:
            raise ValueError("不支持的检索策略或融合方式")
        filters = self.infer_filters(query, filters)
        eligible = []
        for i, chunk in enumerate(self.store.chunks):
            if all(getattr(chunk, k) in (v if isinstance(v, list) else [v]) for k, v in filters.items()):
                eligible.append(i)
        if not eligible:
            return [], filters
        # 先过滤，再在子集中分别做 FAISS 和 BM25，避免 post-filter 丢失候选。
        matrix = np.ascontiguousarray(self.store.vectors[eligible], dtype="float32")
        subindex = faiss.IndexFlatIP(matrix.shape[1])
        subindex.add(matrix)
        scope = [
            value
            for key in ["company", "period"]
            for value in (filters.get(key, []) if isinstance(filters.get(key, []), list) else [filters[key]])
            if value and value not in query
        ]
        qvector = self.encoder.encode([" ".join(scope + [query])], query=True)
        count = min(len(eligible), self.settings.recall_k)
        _, dense_order = subindex.search(qvector, count)
        dense = matrix @ qvector[0]
        bm25 = BM25Okapi([self.lexical[i] for i in eligible]).get_scores(tokens(query))
        d_order = list(map(int, dense_order[0]))
        b_order = [int(i) for i in np.argsort(-bm25, kind="stable")[:count] if bm25[i] > 0]
        dr = {i: r + 1 for r, i in enumerate(d_order)}
        br = {i: r + 1 for r, i in enumerate(b_order)}
        candidates = set(d_order) | set(b_order)
        scores = {}
        for i in candidates:
            if strategy == "dense":
                scores[i] = float(dense[i])
            elif strategy == "bm25":
                scores[i] = float(bm25[i])
            elif fusion == "rrf":
                scores[i] = sum(1 / (self.settings.rrf_k + rank[i]) for rank in [dr, br] if i in rank)
            else:
                # 明确使用候选子集 min-max 归一化，再做 0.7 / 0.3 融合。
                dn = (dense[i] - dense.min()) / max(float(np.ptp(dense)), 1e-8)
                bn = (bm25[i] - bm25.min()) / max(float(np.ptp(bm25)), 1e-8)
                scores[i] = float(0.7 * dn + 0.3 * bn)
        ranked = sorted(candidates, key=lambda i: (-scores[i], self.store.chunks[eligible[i]].id))
        limit = top_k or self.settings.top_k
        relevance = dict(scores)
        fused_rank = {i: r + 1 for r, i in enumerate(ranked)}
        rerank_score = {}
        self.last_rerank = {
            "enabled": False,
            "reason": "too_few_candidates" if self.reranker.enabled else getattr(self.reranker, "reason", "off"),
        }
        # 精排插在融合之后、门控之前：只重排融合 top-N，MMR/去重继续在重排后的顺序上进行。
        if self.reranker.enabled and len(ranked) > limit:
            pool = ranked[: self.settings.rerank_candidates]
            passages = [passage_text(self.store.chunks[eligible[i]]) for i in pool]
            try:
                order, rerank_scores, self.last_rerank = self.reranker.rerank(query, passages, len(passages))
                ranked = [pool[i] for i in order]
                relevance = {pool[i]: float(s) for i, s in enumerate(rerank_scores)}
                rerank_score = dict(relevance)
            except Exception as exc:
                # 推理失败不阻塞回答：保留 RRF 顺序，并在 trace 中如实记录。
                self.last_rerank = {"enabled": False, "reason": f"failed:{type(exc).__name__}"}
        selected = []
        if diversify:
            normalized = {
                i: (relevance[i] - min(relevance.values()))
                / max(max(relevance.values()) - min(relevance.values()), 1e-8)
                for i in relevance
            }
            while ranked and len(selected) < limit:
                if not selected:
                    best = ranked[0]
                else:
                    best = max(
                        ranked,
                        key=lambda i: (
                            self.settings.mmr_lambda * normalized[i]
                            - (1 - self.settings.mmr_lambda)
                            * max(float(matrix[i] @ matrix[j]) for j in selected)
                        ),
                    )
                ranked.remove(best)
                if not any(
                    near_duplicate(self.store.chunks[eligible[best]], self.store.chunks[eligible[j]])
                    for j in selected
                ):
                    selected.append(best)
        else:
            selected = ranked[:limit]
        return [
            Hit(
                chunk=self.store.chunks[eligible[i]],
                score=float(scores[i]),
                dense_score=float(dense[i]),
                bm25_score=float(bm25[i]),
                coverage=coverage(query, self.store.chunks[eligible[i]].text, self.companies),
                dense_rank=dr.get(i),
                bm25_rank=br.get(i),
                fused_rank=fused_rank.get(i),
                rerank_score=rerank_score.get(i),
            )
            for i in selected
        ], filters
