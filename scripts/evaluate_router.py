"""E8 路由准确率 + DIRECT 成本收益。无外部 API。

准确率：路由策略 vs 标注；成本：DIRECT 题若走检索需要多少证据字符与耗时（离线补测，仅用于度量）。
"""

import json
import sys
from datetime import datetime, timezone
from time import perf_counter

from invest_rag.core.config import ROOT, Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore


def read_cases(name):
    return [
        json.loads(line)
        for line in (ROOT / "data/eval" / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    settings = Settings()
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    store = IndexStore.load(settings, encoder)
    service = RAGService(store, encoder, settings)
    rows, direct_costs = [], []
    for case in read_cases("router.jsonl"):
        start = perf_counter()
        result = service.ask(case["question"], case["filters"])
        elapsed = (perf_counter() - start) * 1000
        predicted = result.trace["route"]["strategy"]
        rows.append(
            dict(
                id=case["id"],
                expected=case["expected"],
                predicted=predicted,
                status=result.status,
                refused_after_route=result.status != "answered" and case["expected"] != "REFUSE",
                route_reason=result.trace["route"]["reason"],
                gate_reason=result.trace.get("gate_reason"),
                latency_ms=round(elapsed, 1),
                correct=predicted == case["expected"],
            )
        )
        if case["expected"] == "DIRECT":
            # 离线补测：若该题走检索，需要多少证据字符与耗时。不影响线上路径。
            start = perf_counter()
            hits, _ = service.retriever.search(case["question"])
            direct_costs.append(
                dict(
                    id=case["id"],
                    direct_ms=round(elapsed, 1),
                    retrieval_ms=round((perf_counter() - start) * 1000, 1),
                    avoided_evidence_chars=sum(len(h.chunk.parent_text or h.chunk.text) for h in hits),
                    avoided_candidates=len(hits),
                )
            )
    labels = sorted({r["expected"] for r in rows} | {r["predicted"] for r in rows})
    confusion = {truth: {pred: 0 for pred in labels} for truth in labels}
    for r in rows:
        confusion[r["expected"]][r["predicted"]] += 1
    per_label = {
        label: dict(
            cases=sum(confusion[label].values()), correct=confusion[label][label],
            accuracy=round(confusion[label][label] / sum(confusion[label].values()), 4),
        )
        for label in labels if sum(confusion[label].values())
    }
    total = len(rows)
    correct = sum(r["correct"] for r in rows)
    report = dict(
        experiment="E8",
        measurement_scope="路由标注对照完整ask的route；DIRECT成本为ask直答与Retriever.search检索耗时对照",
        created_at=datetime.now(timezone.utc).isoformat(),
        corpus_fingerprint=store.manifest["corpus_fingerprint"],
        questions=total,
        accuracy=round(correct / total, 4),
        per_label=per_label,
        confusion=confusion,
        direct_cost=dict(
            cases=len(direct_costs),
            avoided_evidence_chars_total=sum(d["avoided_evidence_chars"] for d in direct_costs),
            avoided_evidence_chars_avg=round(
                sum(d["avoided_evidence_chars"] for d in direct_costs) / max(1, len(direct_costs)), 1
            ),
            direct_latency_avg_ms=round(sum(d["direct_ms"] for d in direct_costs) / max(1, len(direct_costs)), 1),
            retrieval_latency_avg_ms=round(
                sum(d["retrieval_ms"] for d in direct_costs) / max(1, len(direct_costs)), 1
            ),
            rows=direct_costs,
            note="token 数取决于分词器，此处只报告字符数与耗时，不做换算。",
        ),
        rows=rows,
        refused_after_route=[r["id"] for r in rows if r["refused_after_route"]],
        note="标注集为自建回归集，非盲测。准确率按路由判定（route.strategy）计；路由正确但门控拒答另列 refused_after_route。",
    )
    (ROOT / "reports/e8_router.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"rows", "direct_cost"}}, ensure_ascii=False, indent=2))
    print("direct_cost:", json.dumps({k: v for k, v in report["direct_cost"].items() if k != "rows"}, ensure_ascii=False))
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print("路由错误：", json.dumps(wrong, ensure_ascii=False))
    print("路由正确但被拒答：", report["refused_after_route"])


if __name__ == "__main__":
    main()
