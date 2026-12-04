"""Score captured HTTP answers with offline LangSmith evaluators and native Ragas metrics."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from uuid import NAMESPACE_URL, uuid5

import httpx
from capture_framework_blackbox import CASES, ROOT
from dotenv import load_dotenv
from langsmith.evaluation import evaluate
from langsmith.schemas import Example
from openai import AsyncOpenAI

GATES = {"http_ok": 1.0, "status_matches": 1.0, "citation_integrity": 1.0, "answer_numbers": 1.0,
         "search_top3_all_facts": 0.80, "cited_all_facts": 1.0, "summary_window": 1.0,
         "search_context_recall": 0.80, "answer_accuracy": 0.90, "faithfulness": 0.95}
FOOTER = "本回答仅用于公开信息检索与学习，不构成投资建议。历史报告不代表当前情况。"


def has_number(text, number):
    # Compare complete signed numeric tokens, retaining decimal and thousands semantics.
    from decimal import Decimal
    tokens = re.findall(r"(?<![\d.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d.])", text)
    return any(Decimal(t.replace(",", "")) == Decimal(number) for t in tokens)


def contains_facts(facts, items):
    return all(any(c["company"] == f["company"] and c["period"] == f["period"]
                   and has_number(c["excerpt"], f["value"]) for c in items) for f in facts)


def cite_verified(db, citation):
    source = db.execute("""SELECT p.text FROM pages p JOIN reports r ON r.id=p.report_id
        WHERE p.report_id=? AND p.page=? AND r.company=? AND r.period=? AND r.source_url=?""",
                        (citation["doc_id"], citation["page"], citation["company"],
                         citation["period"], citation["source_url"])).fetchone()
    return bool(source and citation["excerpt"].strip() and citation["excerpt"] in source[0])


def offline_scores(rows):
    def replay(inputs):
        row = rows[inputs["id"]]
        return {"ask": row["ask"], "search": row["search"]}

    def checks(outputs, reference_outputs):
        ask, search = outputs["ask"], outputs["search"]
        citations, answer = ask.get("citations", []), ask.get("answer", "")
        expected = reference_outputs["expected_status"]
        metrics = {"http_ok": all(endpoint.get("http_status") == 200 for endpoint in (ask, search)),
                   "status_matches": ask.get("status") == expected}
        facts = reference_outputs["facts"]
        ids = {c["citation"] for c in citations}
        refs = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        with sqlite3.connect((ROOT / "data/report_archive/archive.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            metrics["citation_integrity"] = (bool(citations) and len(ids) == len(citations) and refs == ids
                                             and all(cite_verified(db, c) for c in citations)
                                             if facts else not citations and not refs)
        if facts:
            metrics.update(answer_numbers=all(has_number(answer, f["value"]) for f in facts),
                           search_top3_all_facts=contains_facts(facts, search.get("results", [])[:3]),
                           cited_all_facts=contains_facts(facts, citations))
        return {"results": [{"key": k, "score": int(v)} for k, v in metrics.items()]}

    examples = [Example(id=uuid5(NAMESPACE_URL, k), inputs={"id": k, "question": r["question"]},
                        outputs={field: r[field] for field in ("expected_status", "facts")})
                for k, r in rows.items()]
    experiment = evaluate(replay, data=examples, evaluators=[checks], upload_runs=False, max_concurrency=0)
    return {e["example"].inputs["id"]: {v.key: v.score for v in e["evaluation_results"]["results"]}
            for e in experiment}


async def semantic(rows):
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerAccuracy, ContextRecall, Faithfulness

    model = os.environ["RAG_LLM_MODEL"]
    trust = os.getenv("RAG_LLM_TRUST_ENV", "true").lower() == "true"
    async with AsyncOpenAI(api_key=os.environ["RAG_LLM_API_KEY"], base_url=os.environ["RAG_LLM_BASE_URL"],
                           http_client=httpx.AsyncClient(trust_env=trust), timeout=50, max_retries=0) as client:
        llm = llm_factory(model, client=client, max_tokens=6000)
        accuracy, recall, faith = AnswerAccuracy(llm=llm), ContextRecall(llm=llm), Faithfulness(llm=llm)
        limit = asyncio.Semaphore(3)

        async def score(case_id, metric, kwargs):
            async with limit:
                try:
                    result = await asyncio.wait_for(metric.ascore(**kwargs), timeout=140)
                    value = float(result.value)
                    if not math.isfinite(value):
                        raise ValueError("non-finite metric value")
                    return case_id, metric.name, {"value": value}
                except Exception as exc:
                    print(case_id, metric.name, type(exc).__name__, flush=True)
                    return case_id, metric.name, {"error": type(exc).__name__}

        jobs = []
        for key, row in rows.items():
            if not row["facts"]:
                continue
            q = " ".join([*row["filters"].values(), row["question"]]).strip()
            body = re.sub(r"\[\d+\]", "", row["ask"].get("answer", "").removesuffix(FOOTER)).strip()
            def contexts(items):
                return [f"{c['company']} {c['period']} 年报 第{c['page']}页\n{c['excerpt']}" for c in items]
            jobs.extend([score(key, accuracy, dict(user_input=q, response=body, reference=row["reference"])),
                         score(key, recall, dict(user_input=q, reference=row["reference"],
                                                 retrieved_contexts=contexts(row["search"].get("results", [])))),
                         score(key, faith, dict(user_input=q, response=body,
                                                retrieved_contexts=contexts(row["ask"].get("citations", []))))])
        scores = {key: {} for key, row in rows.items() if row["facts"]}
        for result in asyncio.as_completed(jobs):
            key, metric, details = await result
            scores[key]["search_context_recall" if metric == "context_recall" else metric] = details
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "reports/framework-blackbox-http.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/framework-blackbox-scores.json")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    capture = json.loads(args.input.read_text(encoding="utf-8"))
    cases = [json.loads(s) for s in CASES.read_text(encoding="utf-8").splitlines()]
    if (hashlib.sha256(CASES.read_bytes()).hexdigest() != capture["dataset_sha256"] or
            [{k: r[k] for k in c} for r, c in zip(capture["rows"], cases, strict=True)] != cases):
        raise ValueError("Capture does not match the complete frozen dataset")
    rows = {r["id"]: r for r in capture["rows"]}
    rules = offline_scores(rows)
    judges = asyncio.run(semantic(rows))
    probe = capture["pagination_probe"]
    probe_ok = (all(probe[k]["http_status"] == 200 for k in ("search", "search/summary"))
                and probe["search"]["body"]["results"] == [] and probe["search/summary"]["body"]["status"] == "empty")
    gates = {}
    for name, threshold in GATES.items():
        if name == "summary_window":
            values = [int(probe_ok)]
        elif name in {"search_context_recall", "faithfulness", "answer_accuracy"}:
            values = [r.get(name, {}).get("value") for r in judges.values()]
        else:
            values = [rules.get(k, {}).get(name) for k, r in rows.items()
                      if r["facts"] or name in {"http_ok", "status_matches", "citation_integrity"}]
        valid = [v for v in values if v is not None]
        avg = mean(valid) if valid else None
        gates[name] = {"mean": avg, "scored": len(valid), "expected": len(values), "threshold": threshold,
                       "pass": avg is not None and len(valid) == len(values) and avg >= threshold}
    result = {"dataset_sha256": capture["dataset_sha256"], "capture_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "versions": {k: version(k) for k in ("ragas", "langsmith")}, "judge": os.environ["RAG_LLM_MODEL"],
              "langsmith_upload": False, "langsmith": rules, "ragas": judges, "gates": gates,
              "passed": all(g["pass"] for g in gates.values())}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(gates, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

