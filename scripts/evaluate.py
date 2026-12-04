"""无外部 API。检索指标与答案人工判分严格区分。"""

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from invest_rag.core.config import ROOT, Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore
from invest_rag.retrieval.diversity import near_duplicate
from invest_rag.retrieval.service import Retriever


def read_cases(name):
    return [
        json.loads(line)
        for line in (ROOT / "data/eval" / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate(store, encoder, settings, strategy="hybrid", fusion="rrf", diversify=True):
    retriever = Retriever(store, encoder, settings)
    rows = []
    for case in read_cases("retrieval.jsonl"):
        start = perf_counter()
        hits, filters = retriever.search(case["question"], case["filters"], strategy, fusion, diversify)
        docs = {h.chunk.doc_id for h in hits}
        group_hits = [bool(set(g) & docs) for g in case["expected_groups"]]
        parent = "\n".join(h.chunk.parent_text or h.chunk.text for h in hits)
        redundant = sum(
            any(near_duplicate(h.chunk, previous.chunk) for previous in hits[:i]) for i, h in enumerate(hits)
        )
        rows.append(
            dict(
                id=case["id"],
                category=case["category"],
                hit_at_3=any(group_hits),
                all_sources_at_3=all(group_hits),
                source_group_recall=sum(group_hits) / len(group_hits),
                evidence_anchor_coverage=all(a in parent for a in case["expected_anchors"]),
                duplicate_ratio=redundant / max(len(hits), 1),
                retrieved_documents=[h.chunk.doc_id for h in hits],
                filters=filters,
                latency_ms=(perf_counter() - start) * 1000,
            )
        )
    return dict(
        questions=len(rows),
        hit_at_3=float(np.mean([r["hit_at_3"] for r in rows])),
        all_sources_at_3=float(np.mean([r["all_sources_at_3"] for r in rows])),
        source_group_recall=float(np.mean([r["source_group_recall"] for r in rows])),
        evidence_anchor_coverage=float(np.mean([r["evidence_anchor_coverage"] for r in rows])),
        duplicate_ratio=float(np.mean([r["duplicate_ratio"] for r in rows])),
        p50_ms=float(np.median([r["latency_ms"] for r in rows])),
        rows=rows,
    )


def gate_evaluation(store, encoder, settings, filename="guardrails.jsonl", use_gate=True):
    service = RAGService(store, encoder, settings)
    rows = []
    for case in read_cases(filename):
        result = service.ask(case["question"], use_gate=use_gate)
        rows.append(
            dict(**case, answered=result.status == "answered", status=result.status, trace=result.trace)
        )
    negative = [r for r in rows if not r["answerable"]]
    positive = [r for r in rows if r["answerable"]]
    return dict(
        questions=len(rows),
        unanswerable=len(negative),
        answerable=len(positive),
        unsupported_answer_rate=sum(r["answered"] for r in negative) / max(1, len(negative)),
        supported_answer_rate=sum(r["answered"] for r in positive) / max(1, len(positive)),
        rows=rows,
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    from invest_rag.interfaces.cli import runtime_settings

    runtime = runtime_settings()
    if runtime.archive_path is not None:
        from evaluate_full_archive import main as evaluate_archive

        print("全文档案已启用，使用冻结的全报告来源定位题验收；旧摘录 E1–E5 报告保留。")
        evaluate_archive(["--ef-search", str(runtime.hnsw_ef_search)])
        return
    settings = Settings()
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    store = IndexStore.load(settings, encoder)
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    result = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        measurement_scope={"retrieval": "Retriever.search 单次检索", "guardrails": "RAGService.ask 完整问答",
                           "generation": "RAGService.ask 完整问答，本地证据摘录"},
        model_signature=encoder.signature,
        corpus_fingerprint=store.manifest["corpus_fingerprint"],
        index=store.manifest,
        retrieval=evaluate(store, encoder, settings),
        guardrails=gate_evaluation(store, encoder, settings),
        calibration=gate_evaluation(store, encoder, settings, "gate_calibration.jsonl"),
    )
    (output / "evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: {k: v for k, v in result[key].items() if k != "rows"}
                for key in ["retrieval", "guardrails", "calibration"]
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.experiments:
        experiments = []

        def run(label, group, current_store=store, current_settings=settings, **kwargs):
            metrics = evaluate(current_store, encoder, current_settings, **kwargs)
            experiments.append(
                dict(
                    experiment=group,
                    measurement_scope="Retriever.search 单次检索",
                    label=label,
                    **{k: v for k, v in metrics.items() if k != "rows"},
                    details=metrics["rows"],
                )
            )
            print(
                label,
                "hit@3",
                round(metrics["hit_at_3"], 4),
                "all",
                round(metrics["all_sources_at_3"], 4),
                "duplicates",
                round(metrics["duplicate_ratio"], 4),
                flush=True,
            )

        # E1 只改变分块参数；其余条件固定。
        for size in [300, 500, 800]:
            for overlap in [0, 100]:
                current = replace(settings, chunk_size=size, overlap=overlap)
                current_store = (
                    store if current == settings else IndexStore.build(current, encoder, persist=False)
                )
                run(f"chunk={size},overlap={overlap}", "E1", current_store, current)
        for strategy in ["dense", "hybrid"]:
            run(strategy, "E2", strategy=strategy)
        for fusion in ["rrf", "weighted"]:
            run(fusion, "E3", fusion=fusion)
        for diversify in [False, True]:
            run("MMR+dedup=" + str(diversify), "E4", diversify=diversify)
        for enabled in [False, True]:
            metrics = gate_evaluation(store, encoder, settings, use_gate=enabled)
            experiments.append(dict(experiment="E5", label="gate=" + str(enabled),
                                    measurement_scope="RAGService.ask 完整问答，仅切换相关性门控", **metrics))
            print("gate", enabled, "unsupported_answer_rate", metrics["unsupported_answer_rate"], flush=True)
        (output / "experiments.json").write_text(
            json.dumps(experiments, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    # 生成层的正确性不冒充自动测试结果，人工评审留空。
    manual = "id,question,reference_answer,answer_correct_0_or_1,unit_period_correct_0_or_1,notes\n"
    import csv
    import io

    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(manual.strip().split(","))
    service = RAGService(store, encoder, settings)
    answers = []
    for case in read_cases("retrieval.jsonl"):
        answer = service.ask(case["question"], case["filters"])
        writer.writerow([case["id"], case["question"], case["reference_answer"], "", "", ""])
        answers.append(
            dict(
                id=case["id"],
                reference_answer=case["reference_answer"],
                expected_anchors=case["expected_anchors"],
                answer_anchors_present=all(a in answer.answer for a in case["expected_anchors"]),
                **answer.to_dict(),
            )
        )
    (output / "manual_review_template.csv").write_text(stream.getvalue(), encoding="utf-8-sig")
    # 反复运行评测不能清空用户已经填写的人工评分。
    if not (output / "manual_review.csv").exists():
        (output / "manual_review.csv").write_text(stream.getvalue(), encoding="utf-8-sig")
    (output / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
    result["generation"] = dict(
        mode="extractive",
        answered=sum(a["status"] == "answered" for a in answers),
        questions=len(answers),
        answer_anchor_coverage=sum(a["answer_anchors_present"] for a in answers) / len(answers),
        missing_anchor_ids=[a["id"] for a in answers if not a["answer_anchors_present"]],
    )
    (output / "evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Generation anchor check:", json.dumps(result["generation"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
