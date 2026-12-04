"""冻结覆盖全部财报的银标题，比较分块方案，选择后可构建完整全文 HNSW 索引。"""

import argparse
import gc
import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from invest_rag.core.config import ROOT, Settings
from invest_rag.data.chunk_evaluation import build_cases, score_case
from invest_rag.data.chunking import CANDIDATES
from invest_rag.data.corpus import archive_pages, page_chunks, source_fingerprint
from invest_rag.data.online import utc_now
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore, embedding_text
from invest_rag.retrieval.service import Retriever


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def progress(label):
    last = 0.0

    def report(done, total):
        nonlocal last
        now = perf_counter()
        if now - last >= 5 or done == total:
            print(json.dumps({"stage": label, "done": done, "total": total}), flush=True)
            last = now
    return report


def summarize(rows):
    result = {key: float(np.mean([r[key] for r in rows])) for key in
              ["page_hit_at_3", "row_hit_at_3", "quote_hit_at_3", "row_mrr_at_3"]}
    result.update(questions=len(rows), p50_ms=float(np.percentile([r["ms"] for r in rows], 50)),
                  p95_ms=float(np.percentile([r["ms"] for r in rows], 95)))
    result["quality_score"] = (0.45 * result["row_hit_at_3"] + 0.35 * result["quote_hit_at_3"]
                               + 0.15 * result["row_mrr_at_3"] + 0.05 * result["page_hit_at_3"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "openvino"], default="openvino")
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--expected-reports", type=int, default=100)
    parser.add_argument("--output", default=str(ROOT / "reports/chunking-comparison.json"))
    args = parser.parse_args()
    os.environ["RAG_EMBEDDING_BACKEND"] = args.backend
    os.environ["RAG_EMBEDDING_DEVICE"] = args.device
    faiss.omp_set_num_threads(4)
    settings = replace(Settings(), archive_path=ROOT / "data/report_archive/archive.sqlite")
    pages = archive_pages(settings.archive_path)
    reports = {p.metadata["doc_id"] for p in pages}
    if len(reports) != args.expected_reports:
        raise ValueError(f"本次验收预期 {args.expected_reports} 份报告，实际 {len(reports)}")
    source_hash = source_fingerprint(settings)
    cases, sampled = build_cases(pages)
    case_path = ROOT / "data/eval/archive-chunking.jsonl"
    case_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "dataset_frozen", "reports": len(reports), "source_pages": len(pages),
                      "sampled_pages": len(sampled), "cases": len(cases),
                      "development": sum(c["split"] == "development" for c in cases),
                      "holdout": sum(c["split"] == "holdout" for c in cases)}), flush=True)
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    encoder.progress = progress("query_embeddings")
    encoder.encode([c["question"] for c in cases], query=True)
    result = {"created_at": utc_now(), "source_fingerprint": source_hash, "model_signature": encoder.signature,
              "retrieval_algorithm": Retriever.ALGORITHM_VERSION,
              "embedding_backend": encoder.backend_info, "source_reports": len(reports),
              "source_pages": len(pages), "sampled_pages": len(sampled), "questions": len(cases),
              "selection_rule": "Development quality score; within 0.005 prefer lower truncation, fewer chunks, then latency. Holdout companies are excluded from selection.",
              "limitations": "Source-span silver labels, not independently human-annotated answer accuracy. Comparison corpus contains evidence pages and keyword distractors from all 100 reports; final evaluation uses all pages.",
              "candidates": []}
    output = Path(args.output)
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if (previous.get("source_fingerprint") == source_hash and previous.get("model_signature") == encoder.signature
                and previous.get("retrieval_algorithm") == Retriever.ALGORITHM_VERSION):
            result["candidates"] = previous["candidates"]
    for spec in CANDIDATES:
        if any(r["chunking"] == spec.to_dict() for r in result["candidates"]):
            continue
        print(json.dumps({"stage": "candidate", "chunking": spec.to_dict()}), flush=True)
        chunks = list(page_chunks(sampled, spec, encoder.tokenizer))
        texts = [embedding_text(c) for c in chunks]
        encoded_lengths = encoder.tokenizer(texts, add_special_tokens=True, truncation=False,
                                            return_length=True)["length"]
        truncated = sum(n > encoder.model.max_seq_length for n in encoded_lengths) / len(chunks)
        encoder.progress = progress(spec.method + "_embeddings")
        begin = perf_counter()
        vectors = encoder.encode(texts)
        embedding_seconds = perf_counter() - begin
        lexical = IndexStore.prepare_lexical(chunks, progress(spec.method + "_lexical"))
        store = IndexStore(chunks, vectors, {"index": IndexStore.index_config(settings)}, lexical=lexical)
        retriever = Retriever(store, encoder, replace(settings, retrieval_cache_enabled=False))
        rows = []
        for i, case in enumerate(cases):
            started = perf_counter()
            hits, _ = retriever.search(case["question"], {"company": case["company"], "period": case["period"]})
            row = {"id": case["id"], "split": case["split"], "ms": (perf_counter() - started) * 1000,
                   **score_case(case, hits)}
            rows.append(row)
            if i % 100 == 0:
                print(json.dumps({"stage": spec.method + "_evaluation", "done": i, "total": len(cases)}), flush=True)
        measured = {"chunking": spec.to_dict(), "chunks": len(chunks), "embedding_seconds": embedding_seconds,
                    "embedding_truncation_rate": truncated, "index_bytes": int(faiss.serialize_index(store.faiss).nbytes),
                    "development": summarize([r for r in rows if r["split"] == "development"]),
                    "holdout": summarize([r for r in rows if r["split"] == "holdout"]), "rows": rows}
        result["candidates"].append(measured)
        write_json(output, result)
        print(json.dumps({k: v for k, v in measured.items() if k != "rows"}, ensure_ascii=False), flush=True)
        retriever.close()
        del retriever, store, chunks, lexical, vectors, texts
        gc.collect()
    best = max(r["development"]["quality_score"] for r in result["candidates"])
    eligible = [r for r in result["candidates"] if r["development"]["quality_score"] >= best - 0.005]
    selected = min(eligible, key=lambda r: (r["embedding_truncation_rate"], r["chunks"], r["development"]["p95_ms"]))
    result["selected"] = selected["chunking"]
    write_json(output, result)
    print(json.dumps({"selected": result["selected"]}), flush=True)
    if args.build:
        spec = selected["chunking"]
        final_settings = replace(settings, chunk_method=spec["method"], chunk_size=spec["size"], overlap=spec["overlap"])
        encoder.progress = progress("full_archive_embeddings")
        encoder.lexical_progress = progress("full_archive_lexical")
        started = perf_counter()
        store = IndexStore.build(final_settings, encoder)
        if (len({c.doc_id for c in store.chunks}) != args.expected_reports
                or len({(c.doc_id, c.page) for c in store.chunks}) != len(pages)):
            raise ValueError("全文向量覆盖未达到预期报告数量及全部非空页")
        result["full_index"] = {**store.manifest, "build_seconds": perf_counter() - started,
                                "version": (settings.index_dir / "CURRENT").read_text().strip()}
        write_json(output, result)
        print(json.dumps({"stage": "full_index_complete", "chunks": len(store.chunks),
                          "reports": store.manifest["documents"], "pages": store.manifest["pages"]}), flush=True)


if __name__ == "__main__":
    main()
