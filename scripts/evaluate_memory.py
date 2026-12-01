"""E9 多轮指代成功率：按序列跑 Session，检查每轮补全后的主体/报告期与状态，并统计压缩触发。无外部 API。"""

import json
import sys
from datetime import datetime, timezone

from invest_rag.core.config import ROOT, Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore
from invest_rag.memory.session import Session


def read_sequences():
    return json.loads((ROOT / "data/eval/memory.json").read_text(encoding="utf-8"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    settings = Settings()
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    store = IndexStore.load(settings, encoder)
    service = RAGService(store, encoder, settings)
    sequences, turn_rows = [], []
    for case in read_sequences():
        session = Session()
        rows = []
        for step in case["turns"]:
            result = service.ask(step["question"], session=session)
            memory = result.trace["memory"]
            resolved = memory["resolved_question"]
            inherited = memory["inherited"]
            route_companies = result.trace["route"]["companies"]
            # 主体定位以“补全后的提问或路由识别到的公司”为准（别名如“i茅台”也能定位到公司）。
            company_ok = all(c in resolved or c in route_companies for c in step.get("company", []))
            period_ok = all(p in resolved for p in step.get("period", []))
            status_ok = step.get("status", result.status) == result.status
            inherit_ok = ("inherited" not in step) or (
                bool(inherited["company"] or inherited["period"]) == step["inherited"]
            )
            strategy_ok = step.get("strategy", result.trace["route"]["strategy"]) == result.trace["route"]["strategy"]
            rows.append(
                dict(
                    question=step["question"],
                    resolved_question=resolved,
                    inherited=inherited,
                    carried_intent=memory.get("carried_intent"),
                    status=result.status,
                    gate_reason=result.trace.get("gate_reason"),
                    companies=[s["chunk"]["company"] for s in result.sources],
                    periods=[s["chunk"]["period"] for s in result.sources],
                    session_stats=memory.get("session"),
                    ok=company_ok and period_ok and status_ok and inherit_ok and strategy_ok,
                    checks=dict(company=company_ok, period=period_ok, status=status_ok, inherit=inherit_ok, strategy=strategy_ok),
                    after_compaction=step.get("after_compaction", False),
                    compaction_had_fired=(memory.get("session") or {}).get("compactions", 0) > 0,
                )
            )
        sequences.append(dict(id=case["id"], turns=len(rows), ok=all(r["ok"] for r in rows), rows=rows))
        turn_rows.extend(dict(sequence=case["id"], **r) for r in rows)
    compaction_seqs = [s["id"] for s in sequences if any(r["compaction_had_fired"] for r in s["rows"])]
    post_compaction = [r for r in turn_rows if r["after_compaction"]]
    report = dict(
        experiment="E9",
        measurement_scope="携带Session的RAGService.ask完整多轮问答",
        created_at=datetime.now(timezone.utc).isoformat(),
        corpus_fingerprint=store.manifest["corpus_fingerprint"],
        sequences=len(sequences),
        turns=len(turn_rows),
        turn_success_rate=round(sum(r["ok"] for r in turn_rows) / len(turn_rows), 4),
        sequence_success_rate=round(sum(s["ok"] for s in sequences) / len(sequences), 4),
        inherited_turns=sum(bool(r["inherited"]["company"] or r["inherited"]["period"]) for r in turn_rows),
        compaction=dict(
            triggered_sequences=compaction_seqs,
            post_compaction_checks=len(post_compaction),
            post_compaction_ok=sum(r["ok"] for r in post_compaction),
            note="压缩触发率以上述序列数计；信息保留检查=压缩后指代是否仍正确。",
        ),
        sequences_detail=sequences,
        note="序列为自建回归集，非盲测。",
    )
    (ROOT / "reports/e9_memory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sequences_detail"}, ensure_ascii=False, indent=2))
    for s in sequences:
        for r in s["rows"]:
            if not r["ok"]:
                print("未通过：", s["id"], json.dumps({k: r[k] for k in ["question", "resolved_question", "status", "checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
