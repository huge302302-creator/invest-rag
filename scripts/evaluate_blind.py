"""冻结外部独立题集后一次性评测，保留原始回答与人工判分空项。"""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT, Settings
from invest_rag.interfaces.cli import load_service


def read_dataset(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if len(rows) != 30:
        raise ValueError("盲测题必须恰好30题")
    ids = set()
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("题目id必须非空且唯一")
        ids.add(row["id"])
        if not isinstance(row.get("question"), str) or not 1 <= len(row["question"].strip()) <= 1000:
            raise ValueError("每题必须包含有效question")
        if type(row.get("answerable")) is not bool:
            raise ValueError("每题answerable必须是布尔值")
        if set(row.get("filters", {})) - {"company", "period", "doc_type"}:
            raise ValueError("filters仅支持company、period、doc_type")
    if len({r["answerable"] for r in rows}) != 2:
        raise ValueError("盲测集须同时包含可答与不可答题")
    return rows, hashlib.sha256(raw).hexdigest()


def evaluate(service, cases):
    rows = []
    for case in cases:
        answer = service.ask(case["question"], case.get("filters"), enable_llm=False)
        answered = answer.status == "answered"
        pages = {s["chunk"]["page"] for s in answer.sources}
        gold_pages = {p for group in case.get("gold_page_groups", []) for p in group}
        rows.append({**case, "status_matches_label": answered == case["answerable"],
                     "gold_page_hit": bool(pages & gold_pages) if case["answerable"] and gold_pages else None,
                     "manual_answer_correct": None, "manual_unit_period_correct": None,
                     **answer.to_dict()})
    negative = [r for r in rows if not r["answerable"]]
    positive = [r for r in rows if r["answerable"]]
    return {"questions": len(rows), "answerable": len(positive), "unanswerable": len(negative),
            "status_accuracy": sum(r["status_matches_label"] for r in rows) / len(rows),
            "unsupported_answer_rate": sum(r["status"] == "answered" for r in negative) / len(negative),
            "false_refusal_rate": sum(r["status"] != "answered" for r in positive) / len(positive),
            "positive_gold_page_hit_rate": sum(r["gold_page_hit"] is True for r in positive) / len(positive),
            "answer_correctness": None, "rows": rows}


def external_settings(manifest, cases, digest):
    if manifest.get("dataset_kind") != "public_external_holdout" or manifest.get("dataset_sha256") != digest:
        raise ValueError("外部来源清单与冻结题集摘要不一致")
    if manifest["positive"] != sum(r["answerable"] for r in cases) or manifest["questions"] != len(cases):
        raise ValueError("外部题集标签计数与来源清单不一致")
    paths = [(ROOT / manifest[key].replace("\\", "/")).resolve() for key in ("corpus_dir", "index_dir")]
    if any(not path.is_relative_to(ROOT.resolve()) for path in paths):
        raise ValueError("评测目录需要位于项目内")
    return replace(Settings(), corpus_dir=paths[0], index_dir=paths[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--author", required=True, help="独立出题人或题集来源")
    protocol = parser.add_mutually_exclusive_group(required=True)
    protocol.add_argument("--independent", action="store_true", help="独立人工出题，由操作者确认")
    protocol.add_argument("--external-manifest", type=Path, help="公开外部题集及独立评测索引来源清单")
    parser.add_argument("--rebuild-index", action="store_true", help="用当前模型从已冻结的外部语料重建评测索引")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/blind_v1.json")
    args = parser.parse_args()
    cases, digest = read_dataset(args.dataset)
    if args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        if existing.get("status") != "awaiting_independent_dataset":
            parser.error("该输出已包含盲测记录，请使用新的 --output，保留首次结果")
    manifest = json.loads(args.external_manifest.read_text(encoding="utf-8")) if args.external_manifest else None
    settings = external_settings(manifest, cases, digest) if manifest else Settings()
    if args.rebuild_index:
        if not manifest or settings.index_dir.resolve() == Settings().index_dir.resolve():
            parser.error("重建仅适用于外部题集的独立索引")
        from invest_rag.indexing.embeddings import BGEEncoder
        from invest_rag.indexing.store import IndexStore

        encoder = BGEEncoder(settings.model, settings.cache_dir)
        store = IndexStore.build(settings, encoder, persist=False)
        if store.manifest["corpus_fingerprint"] != manifest["corpus_fingerprint"]:
            parser.error("重建语料与冻结来源指纹不一致")
        store.save(settings.index_dir)
        del store, encoder
    service = load_service(settings)
    if manifest and service.store.manifest["corpus_fingerprint"] != manifest["corpus_fingerprint"]:
        parser.error("评测索引与冻结来源清单不一致")
    if service.health()["reranker"]["enabled"]:
        parser.error("blind_v1基线要求关闭精排，使用冻结的默认配置")
    report = {"status": "completed", "created_at": datetime.now(timezone.utc).isoformat(),
              "measurement_scope": "完整 RAGService.ask，本地摘录，状态标签与人工答案质量分别记录",
              "dataset_sha256": digest, "dataset_author": args.author,
              "dataset_kind": "public_external_holdout" if manifest else "independent_human_blind",
              "independence": manifest["independence"] if manifest else "操作者声明出题人未查看现有题库；程序无法验证来源独立性",
              "provenance": manifest,
              "protocol": "仅记录首次结果，结果不用于回调门控阈值；答案正确率待人工核验",
              "backend": service.health(), **evaluate(service, cases)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"rows", "backend"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
