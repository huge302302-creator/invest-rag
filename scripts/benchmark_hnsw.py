"""对比 HNSW 与精确向量检索；真实 BGE 问题验证召回，合成向量独立衡量索引性能。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from invest_rag.core.config import ROOT
from invest_rag.data.online import utc_now
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore
from invest_rag.indexing.vectorstore import ScopedFAISS
from invest_rag.interfaces.cli import runtime_settings


def corpus_check(store, encoder, k):
    vectorstore = ScopedFAISS(store, encoder)
    metrics = ["营业收入", "净利润", "研发投入", "基本每股收益", "经营活动产生的现金流量净额",
               "总资产", "研发费用", "资产负债率"]
    cases = [(company, year, company + year + "年" + metric)
             for company, year in sorted({(c.company, c.period) for c in store.chunks}) for metric in metrics]
    vectors = encoder.encode([question for _, _, question in cases], query=True)
    recalls, scope_errors, count = [], [], 0
    for (company, year, _), query in zip(cases, vectors, strict=True):
        for scope in [{}, {"company": company, "period": year}]:
            eligible = vectorstore.eligible_indices(scope)
            size = min(k, len(eligible))
            exact = np.asarray(eligible)[np.argsort(-(store.vectors[eligible] @ query))[:size]]
            found = vectorstore.similarity_search_with_score_by_vector(query, k=k, filter=scope)
            actual = {doc.metadata["row_index"] for doc, _ in found}
            recalls.append(len(set(exact) & actual) / size)
            if not actual <= set(eligible):
                scope_errors.append(count)
            count += 1
    return {"kind": "actual BGE financial queries, vector-neighbor recall only",
            "indexed_chunks": len(store.chunks), "queries": count, "recall_at_k": float(np.mean(recalls)),
            "minimum_recall_at_k": float(min(recalls)), "scope_errors": scope_errors}


def synthetic_check(count, queries, dimension, k, config):
    rng = np.random.default_rng(20261203)
    vectors = rng.normal(size=(count, dimension)).astype("float32")
    questions = rng.normal(size=(queries, dimension)).astype("float32")
    faiss.normalize_L2(vectors)
    faiss.normalize_L2(questions)
    flat = faiss.IndexFlatIP(dimension)
    flat.add(vectors)
    started = perf_counter()
    graph = faiss.IndexHNSWFlat(dimension, config["m"], faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = config["ef_construction"]
    graph.hnsw.efSearch = config["ef_search"]
    graph.add(vectors)
    build_seconds = perf_counter() - started
    for index in [flat, graph]:
        for q in questions[:5]:
            index.search(q[None, :], k)
    results, latencies = [], []
    for index in [flat, graph]:
        found, elapsed = [], []
        for q in questions:
            started = perf_counter()
            _, ids = index.search(q[None, :], k)
            elapsed.append((perf_counter() - started) * 1000)
            found.append(ids[0])
        results.append(found)
        latencies.append({"p50_ms": round(float(np.percentile(elapsed, 50)), 4),
                          "p95_ms": round(float(np.percentile(elapsed, 95)), 4)})
    recalls = [len(set(a) & set(b)) / k for a, b in zip(*results, strict=True)]
    return {"kind": "synthetic normalized random vectors; excludes embeddings, HTTP, BM25 and LLM",
            "vectors": count, "queries": queries, "dimension": dimension,
            "recall_at_k": float(np.mean(recalls)), "minimum_recall_at_k": float(min(recalls)),
            "flat": latencies[0], "hnsw": latencies[1], "hnsw_build_seconds": round(build_seconds, 3),
            "flat_index_bytes": int(faiss.serialize_index(flat).nbytes),
            "hnsw_index_bytes": int(faiss.serialize_index(graph).nbytes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--output", default=str(ROOT / "reports/hnsw-retrieval.json"))
    args = parser.parse_args()
    if not 1000 <= args.vectors <= 100000 or not 10 <= args.queries <= 1000:
        parser.error("vectors 须为 1000–100000，queries 须为 10–1000")
    faiss.omp_set_num_threads(4)
    settings = runtime_settings()
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    store = IndexStore.load(settings, encoder)
    k = 10
    result = {"created_at": utc_now(), "k": k, "index": store.manifest["index"],
              "actual_corpus": corpus_check(store, encoder, k),
              "synthetic": synthetic_check(args.vectors, args.queries, 128, k, store.manifest["index"]),
              "limitations": "Neighbor recall against exact search, not answer accuracy or LLM throughput; local CPU."}
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if result["actual_corpus"]["scope_errors"] or result["actual_corpus"]["recall_at_k"] < 0.95:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
