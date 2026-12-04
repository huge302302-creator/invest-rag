"""完整 100 份索引的来源覆盖、偏移、模型截断、ANN 召回与冻结题检索验收。"""

import argparse
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from invest_rag.core.config import ROOT, Settings
from invest_rag.data.chunk_evaluation import score_case
from invest_rag.data.corpus import archive_pages
from invest_rag.data.online import utc_now
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore, embedding_text
from invest_rag.retrieval.service import Retriever


def aggregate(rows):
    return {"questions": len(rows), **{key: float(np.mean([r[key] for r in rows])) for key in
            ["page_hit_at_3", "row_hit_at_3", "quote_hit_at_3", "row_mrr_at_3"]},
            "p50_ms": float(np.percentile([r["ms"] for r in rows], 50)),
            "p95_ms": float(np.percentile([r["ms"] for r in rows], 95))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--output", default=str(ROOT / "reports/full-archive-evaluation.json"))
    args = parser.parse_args(argv)
    version = (ROOT / "data/index/CURRENT").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{32}", version):
        raise ValueError("无效索引版本")
    manifest = json.loads((ROOT / "data/index" / version / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("archive_included"):
        raise ValueError("当前索引尚未接入全文档案")
    spec = manifest["chunking"]
    os.environ["RAG_EMBEDDING_BACKEND"] = manifest["embedding_backend"]["engine"]
    os.environ["RAG_EMBEDDING_DEVICE"] = manifest["embedding_backend"]["device"]
    faiss.omp_set_num_threads(4)
    settings = replace(Settings(), archive_path=ROOT / "data/report_archive/archive.sqlite",
                       chunk_method=spec["method"], chunk_size=spec["size"], overlap=spec["overlap"],
                       hnsw_ef_search=args.ef_search)
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    started = perf_counter()
    store = IndexStore.load(settings, encoder)
    print(json.dumps({"stage": "loaded", "chunks": len(store.chunks),
                      "seconds": perf_counter() - started}), flush=True)
    pages = archive_pages(settings.archive_path)
    source = {(p.metadata["doc_id"], p.page): p.text for p in pages}
    intervals = {}
    invalid = []
    for chunk in store.chunks:
        key = chunk.doc_id, chunk.page
        if (key not in source or chunk.parent_text != source[key]
                or source[key][chunk.start:chunk.end] != chunk.text):
            invalid.append(chunk.id)
        intervals.setdefault(key, []).append((chunk.start, chunk.end))
    gaps = []
    for key, text in source.items():
        end = 0
        for left, right in sorted(intervals.get(key, [])):
            if left > end and text[end:left].strip():
                gaps.append([key[0], key[1], end, left])
            end = max(end, right)
        if text[end:].strip():
            gaps.append([key[0], key[1], end, len(text)])
    truncated, max_tokens = 0, 0
    for start in range(0, len(store.chunks), 512):
        texts = [embedding_text(c) for c in store.chunks[start:start + 512]]
        lengths = encoder.tokenizer(texts, truncation=False, return_length=True,
                                    return_attention_mask=False, return_token_type_ids=False)["length"]
        truncated += sum(n > encoder.model.max_seq_length for n in lengths)
        max_tokens = max(max_tokens, max(lengths))
    print(json.dumps({"stage": "coverage", "pages": len(source), "gaps": len(gaps),
                      "invalid_offsets": len(invalid), "truncated": truncated}), flush=True)
    retriever = Retriever(store, encoder, settings)
    cases = [json.loads(line) for line in (ROOT / "data/eval/archive-chunking.jsonl").read_text(encoding="utf-8").splitlines()]
    query_vectors = encoder.encode([c["question"] for c in cases], query=True)
    recalls, rows, tested, scope_errors = [], [], set(), []
    for i, (case, query) in enumerate(zip(cases, query_vectors, strict=True)):
        filters = {"company": case["company"], "period": case["period"]}
        begin = perf_counter()
        hits, _ = retriever.search(case["question"], filters)
        rows.append({"id": case["id"], "split": case["split"], **score_case(case, hits),
                     "ms": (perf_counter() - begin) * 1000,
                     "hits": [{"page": h.chunk.page, "start": h.chunk.start, "end": h.chunk.end}
                              for h in hits]})
        if any((h.chunk.company, h.chunk.period) != (case["company"], case["period"]) for h in hits):
            scope_errors.append(case["id"])
        if case["doc_id"] not in tested:
            eligible = retriever.vectorstore.eligible_indices(filters)
            k = min(20, len(eligible))
            exact = np.asarray(eligible)[np.argsort(-(store.vectors[eligible] @ query))[:k]]
            found = retriever.vectorstore.similarity_search_with_score_by_vector(query, k=k, filter=filters)
            actual = {doc.metadata["row_index"] for doc, _ in found}
            recalls.append(len(set(exact) & actual) / k)
            tested.add(case["doc_id"])
        if i % 50 == 0:
            print(json.dumps({"stage": "retrieval_evaluation", "done": i, "total": len(cases)}), flush=True)
    result = {"created_at": utc_now(), "scope": "all 100 reports, all extracted pages, HNSW hybrid; no paid LLM",
              "retrieval_algorithm": Retriever.ALGORITHM_VERSION,
              "chunking": spec, "index": store.manifest["index"], "chunks": len(store.chunks),
              "reports": len({c.doc_id for c in store.chunks}), "pages": len(intervals),
              "source_pages": len(source), "coverage_gaps": gaps, "invalid_offsets": invalid,
              "truncated_embedding_inputs": truncated, "max_embedding_input_tokens": max_tokens,
              "max_norm_error": float(np.max(np.abs(np.linalg.norm(store.vectors, axis=1) - 1))),
              "ann_scoped_recall_at_20": float(np.mean(recalls)), "ann_minimum_recall_at_20": float(min(recalls)),
              "ann_reports_tested": len(tested), "scope_errors": scope_errors,
              "overall": aggregate(rows),
              "development": aggregate([r for r in rows if r["split"] == "development"]),
              "holdout": aggregate([r for r in rows if r["split"] == "holdout"]), "rows": rows,
              "limitations": "Automatically derived source-span silver labels; all-report coverage is distinct from answer accuracy."}
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"rows", "coverage_gaps", "invalid_offsets"}}, ensure_ascii=False))
    retriever.close()
    if gaps or invalid or truncated or scope_errors or result["reports"] != 100:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
