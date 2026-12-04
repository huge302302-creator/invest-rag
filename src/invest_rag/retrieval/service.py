"""检索编排：预过滤 → 稠密+BM25 召回 → 融合 → （可选）精排 → MMR/去重 → top-k。"""

import hashlib
import re
import threading
from collections import OrderedDict
from pathlib import Path

from rank_bm25 import BM25Okapi

from invest_rag.core.models import Hit
from invest_rag.guardrails.faithfulness import anchor_of
from invest_rag.indexing.vectorstore import ScopedFAISS
from invest_rag.retrieval.cache import digest, make_retrieval_cache
from invest_rag.retrieval.dense import dense_search, passage_text
from invest_rag.retrieval.diversity import select_diverse
from invest_rag.retrieval.financial import FinancialRows
from invest_rag.retrieval.fusion import bm25_order, fuse
from invest_rag.retrieval.lexical import (
    coverage,
    mentioned_companies,
    mentioned_periods,
    requested_row,
    table_labels,
    tokens,
)
from invest_rag.retrieval.personnel import PersonnelRows
from invest_rag.retrieval.rerank import NullReranker


class Retriever:
    ALGORITHM_VERSION = "retrieval-v7-annual-table-scope"

    def __init__(self, store, encoder, settings, reranker=None, cache=None):
        self.store, self.encoder, self.settings = store, encoder, settings
        # 每次请求的诊断状态放线程局部，避免并发请求互相覆盖 trace；共享缓存另用锁保护。
        self._tls = threading.local()
        self._bm25_lock = threading.Lock()
        self._identity_lock = threading.Lock()
        self.vectorstore = ScopedFAISS(store, encoder)
        self.reranker = reranker if reranker is not None else NullReranker()
        self.companies = sorted({c.company for c in store.chunks})
        self.lexical = store.lexical if store.lexical is not None else [
            tokens(f"{c.company} {c.period} {c.title} {c.text}") for c in store.chunks]
        self._bm25: OrderedDict[tuple, BM25Okapi] = OrderedDict()
        self.table_labels = [table_labels(c.text) for c in store.chunks]
        self.financial = FinancialRows(store.chunks)
        self.personnel = PersonnelRows(store.chunks)
        self.cache = cache if cache is not None else make_retrieval_cache(settings)
        self.cache_identity = None
        self.chunks_by_id = {c.id: c for c in store.chunks}

    @property
    def last_rerank(self):
        return getattr(self._tls, "rerank", {"enabled": False, "reason": "not_called"})

    @last_rerank.setter
    def last_rerank(self, value):
        self._tls.rerank = value

    @property
    def last_candidates(self):
        return getattr(self._tls, "candidates", [])

    @last_candidates.setter
    def last_candidates(self, value):
        self._tls.candidates = value

    @property
    def last_cache(self):
        return getattr(self._tls, "cache", {"enabled": self.cache is not None, "status": "not_called"})

    @last_cache.setter
    def last_cache(self, value):
        self._tls.cache = value

    def retrieval_identity(self):
        if self.cache_identity is None:
            with self._identity_lock:
                if self.cache_identity is None:
                    model = Path(self.reranker.name)
                    weights = {}
                    if self.reranker.enabled and model.is_dir():
                        for file in sorted(model.rglob("*")):
                            if file.is_file() and file.suffix in {".json", ".safetensors", ".bin"}:
                                weights[str(file.relative_to(model))] = hashlib.sha256(file.read_bytes()).hexdigest()
                    source_identity = {"files": self.store.manifest["files"]} if self.store.manifest.get("files") else {
                        "chunks": [c.to_dict() for c in self.store.chunks],
                        "vectors": hashlib.sha256(self.store.vectors.tobytes()).hexdigest()}
                    self.cache_identity = digest({"algorithm": self.ALGORITHM_VERSION, "source": source_identity,
                        "manifest": self.store.manifest,
                        "encoder": self.encoder.signature, "reranker": {"name": self.reranker.name,
                        "enabled": self.reranker.enabled, "reason": getattr(self.reranker, "reason", ""),
                        "max_passage_chars": getattr(self.reranker, "max_passage_chars", None), "weights": weights}})
        return self.cache_identity

    def close(self):
        if self.cache is not None:
            self.cache.close()

    def infer_filters(self, query, explicit=None, *, require_all=False):
        filters = {k: v if isinstance(v, list) else [v] for k, v in (explicit or {}).items()}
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
                if require_all and any(v not in requested for v in inferred):
                    filters[key] = []
                else:
                    filters[key] = list(dict.fromkeys(v for v in inferred if v in requested))
            else:
                filters[key] = list(dict.fromkeys(inferred))
        return filters

    def search(self, query, filters=None, strategy="hybrid", fusion="rrf", diversify=True, top_k=None):
        self.last_candidates = []
        self.last_rerank = {"enabled": False, "reason": "no_candidates"}
        if strategy not in {"hybrid", "dense", "bm25"} or fusion not in {"rrf", "weighted"}:
            raise ValueError("不支持的检索策略或融合方式")
        filters = self.infer_filters(query, filters)
        self.last_cache = {"enabled": self.cache is not None, "status": "off"}
        identity = None
        if self.cache is not None:
            normalized = {k: sorted(set(v if isinstance(v, list) else [v])) for k, v in filters.items()}
            identity = digest({"retriever": self.retrieval_identity(), "query": query, "filters": normalized,
                "strategy": strategy, "fusion": fusion, "diversify": diversify, "top_k": top_k or self.settings.top_k,
                "recall_k": self.settings.recall_k, "rrf_k": self.settings.rrf_k,
                "mmr_lambda": self.settings.mmr_lambda, "rerank_candidates": self.settings.rerank_candidates})
            cached = self.cache.get(identity, self.chunks_by_id, filters)
            self.last_cache = {"enabled": True, "status": self.cache.status}
            if cached is not None:
                hits, self.last_candidates, self.last_rerank = cached
                return hits, filters
        eligible = self.vectorstore.eligible_indices(filters)
        if not eligible:
            return [], filters
        scope = [
            value
            for key in ["company", "period"]
            for value in (filters.get(key, []) if isinstance(filters.get(key, []), list) else [filters[key]])
            if value and value not in query
        ]
        count = min(len(eligible), self.settings.recall_k)
        # HNSW 使用原生 IDSelector 限定范围，BM25 在同一范围内召回。
        matrix, qvector, dense, d_order = dense_search(self.store, self.encoder, eligible, query, scope,
                                                     count, self.vectorstore)
        scope_key = tuple(eligible)
        with self._bm25_lock:
            bm25_model = self._bm25.get(scope_key)
            if bm25_model is None:
                bm25_model = BM25Okapi([self.lexical[i] for i in eligible])
                self._bm25[scope_key] = bm25_model
                if len(self._bm25) > 16:
                    self._bm25.popitem(last=False)
            self._bm25.move_to_end(scope_key)
        bm25 = bm25_model.get_scores(tokens(query))
        b_order = bm25_order(bm25, count)
        candidates = set(d_order) | set(b_order)
        row_matches = {}
        preferred = self.financial.preferred(query, eligible) if strategy == "hybrid" else {}
        if strategy == "hybrid":
            preferred.update(self.personnel.preferred(query, eligible))
        if strategy == "hybrid":
            label = requested_row(query, self.companies)
            anchor = anchor_of(query)
            for i, row in enumerate(eligible):
                if label in self.table_labels[row]:
                    chunk = self.store.chunks[row]
                    row_matches[i] = 1 + int(bool(anchor) and anchor in (chunk.parent_text or chunk.text))
        row_matches.update(preferred)
        # 仅对 ANN/BM25/表格行召回的候选计算精确余弦分，供门控与 MMR 使用。
        for i in candidates | row_matches.keys():
            matrix[i] = self.store.vectors[eligible[i]]
            dense[i] = float(matrix[i] @ qvector[0])
        scores, dr, br = fuse(candidates, dense, bm25, d_order, b_order, strategy, fusion, self.settings.rrf_k)
        for i in row_matches:
            scores.setdefault(i, 0.0)
        if preferred:
            # 有完整年度汇总/明确报表口径时，仅向生成环节提供同等优先的完整指标行。
            scores = {i: scores[i] for i in preferred}
        ranked = sorted(scores, key=lambda i: (-row_matches.get(i, 0), -scores[i], self.store.chunks[eligible[i]].id))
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
        # 记录 MMR 前的真实候选次序，供 E7 在同一次 search 中计算 MRR。
        self.last_candidates = [self.store.chunks[eligible[i]].doc_id for i in ranked]
        chunks = {i: self.store.chunks[eligible[i]] for i in relevance}
        if diversify:
            selected = select_diverse(ranked, relevance, matrix, chunks, self.settings.mmr_lambda, limit)
        else:
            selected = ranked[:limit]
        hits = [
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
        ]
        if identity is not None and self.cache is not None and not str(self.last_rerank.get("reason", "")).startswith("failed:"):
            self.cache.put(identity, hits, self.last_candidates, self.last_rerank)
            if self.cache.status in {"write_failed", "oversize"}:
                self.last_cache["status"] = self.cache.status
        return hits, filters
