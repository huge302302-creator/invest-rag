"""E7 精排增益：Hit@3 / MRR@20 / 全部来源覆盖@3，RRF-only 对照 RRF+Cross-Encoder。无外部 API。

模型未就绪时如实写入 status=not_run，不伪造数字。
"""

import json
import sys
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from invest_rag.core.config import ROOT, Settings
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore
from invest_rag.retrieval.rerank import resolve_reranker
from invest_rag.retrieval.service import Retriever


def read_cases(name):
    return [
        json.loads(line)
        for line in (ROOT / "data/eval" / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_rerank(retriever, cases):
    rows = []
    for case in cases:
        start = perf_counter()
        hits, _ = retriever.search(case["question"], case["filters"], top_k=3)
        latency_ms = (perf_counter() - start) * 1000
        docs3 = {h.chunk.doc_id for h in hits}
        group_hits = [bool(set(g) & docs3) for g in case["expected_groups"]]
        docs_wide = retriever.last_candidates[:20]
        first = next(
            (r for r, doc in enumerate(docs_wide, 1) if any(doc in g for g in case["expected_groups"])),
            None,
        )
        rows.append(
            dict(
                id=case["id"],
                hit_at_3=any(group_hits),
                all_sources_at_3=all(group_hits),
                reciprocal_rank=1 / first if first else 0.0,
                latency_ms=latency_ms,
                rerank_enabled=retriever.last_rerank.get("enabled", False),
                rerank_reason=retriever.last_rerank.get("reason"),
                rerank_latency_ms=retriever.last_rerank.get("latency_ms"),
                rerank_changed=retriever.last_rerank.get("changed"),
            )
        )
        print(f"E7 {retriever.reranker.name}: {case['id']} search={latency_ms:.1f}ms "
              f"reranked={rows[-1]['rerank_enabled']}", flush=True)
    return dict(
        questions=len(rows),
        hit_at_3=round(float(np.mean([r["hit_at_3"] for r in rows])), 4),
        all_sources_at_3=round(float(np.mean([r["all_sources_at_3"] for r in rows])), 4),
        mrr_at_20=round(float(np.mean([r["reciprocal_rank"] for r in rows])), 4),
        p50_latency_ms=round(float(np.median([r["latency_ms"] for r in rows])), 1),
        p95_latency_ms=round(float(np.percentile([r["latency_ms"] for r in rows], 95)), 1),
        rerank_applied=sum(r["rerank_enabled"] for r in rows),
        rerank_changed=sum(bool(r["rerank_changed"]) for r in rows),
        rows=rows,
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    settings = Settings()
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    store = IndexStore.load(settings, encoder)
    reranker = resolve_reranker(settings)
    cases = read_cases("retrieval.jsonl")
    report = dict(
        experiment="E7",
        created_at=datetime.now(timezone.utc).isoformat(),
        corpus_fingerprint=store.manifest["corpus_fingerprint"],
        reranker=reranker.name,
        measurement_scope="Retriever.search(top_k=3)，预热后；MRR@20 使用同次调用 MMR 前候选",
    )
    if not reranker.enabled:
        report.update(
            status="not_run",
            reason=reranker.reason,
            hint="设置 RAG_RERANKER_MODEL 为本地 bge-reranker-base 模型目录后重跑。",
        )
    else:
        baseline_retriever = Retriever(store, encoder, settings)
        treatment_retriever = Retriever(store, encoder, settings, reranker)
        for retriever in (baseline_retriever, treatment_retriever):
            for case in cases[:3]:
                retriever.search(case["question"], case["filters"], top_k=3)
        baseline = evaluate_rerank(baseline_retriever, cases)
        treatment = evaluate_rerank(treatment_retriever, cases)
        failed = [r["id"] for r in treatment["rows"] if not r["rerank_enabled"]]
        report["status"] = "failed" if failed else "completed"
        report["not_reranked_ids"] = failed
        report["comparison"] = {"rrf_only": baseline, "rrf_plus_cross_encoder": treatment}
        report["delta"] = {
            key: round(treatment[key] - baseline[key], 4)
            for key in ["hit_at_3", "all_sources_at_3", "mrr_at_20", "p50_latency_ms"]
        }
        timings = [r["rerank_latency_ms"] for r in treatment["rows"] if r["rerank_latency_ms"] is not None]
        report["rerank_latency_p50_ms"] = round(float(np.median(timings)), 1) if timings else None
        report["note"] = "若增益为零，如实保留零；负结果同样是结论。"
    out = ROOT / "reports/e7_rerank.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "comparison"}, ensure_ascii=False, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
