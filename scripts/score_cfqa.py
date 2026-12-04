"""Score the frozen CFQA positives against upstream answers with native Ragas AnswerAccuracy."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import re
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]


async def score(rows):
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerAccuracy

    limit = asyncio.Semaphore(3)
    async with AsyncOpenAI(api_key=os.environ["RAG_LLM_API_KEY"], base_url=os.environ["RAG_LLM_BASE_URL"],
                           http_client=httpx.AsyncClient(trust_env=os.getenv("RAG_LLM_TRUST_ENV", "true").lower() == "true"),
                           timeout=50, max_retries=0) as client:
        metric = AnswerAccuracy(llm=llm_factory(os.environ["RAG_LLM_MODEL"], client=client, max_tokens=6000))

        async def one(row):
            async with limit:
                try:
                    answer = re.sub(r"\[\d+\]", "", row["answer"]).removesuffix(
                        "本回答仅用于公开信息检索与学习，不构成投资建议。历史报告不代表当前情况。").strip()
                    result = await asyncio.wait_for(metric.ascore(user_input=row["question"], response=answer,
                                                                  reference=row["reference_answer"]), 140)
                    value = float(result.value)
                    if not math.isfinite(value):
                        raise ValueError("non-finite score")
                    return {"id": row["id"], "score": value}
                except Exception as exc:
                    return {"id": row["id"], "error": type(exc).__name__}

        return await asyncio.gather(*(one(r) for r in rows if r["answerable"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    raw = args.input.read_bytes()
    capture = json.loads(raw)
    dataset = (ROOT / "data/benchmarks/cfqa/questions.jsonl").read_bytes()
    cases = [json.loads(line) for line in dataset.splitlines()]
    if (capture.get("dataset_kind") != "public_external_holdout"
            or hashlib.sha256(dataset).hexdigest() != capture["dataset_sha256"]
            or any(any(row[k] != value for k, value in case.items())
                   for row, case in zip(capture["rows"], cases, strict=True))):
        raise ValueError("Capture does not match the frozen CFQA references")
    results = asyncio.run(score(capture["rows"]))
    valid = [r["score"] for r in results if "score" in r]
    report = {"capture_sha256": hashlib.sha256(raw).hexdigest(), "dataset_sha256": capture["dataset_sha256"],
              "judge": os.environ["RAG_LLM_MODEL"], "ragas": version("ragas"), "metric": "AnswerAccuracy",
              "population": "All answerable examples in the public frozen CFQA slice; local extractive answers",
              "expected": len(results), "scored": len(valid), "mean": mean(valid) if valid else None, "rows": results}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "rows"})
    return 0 if len(valid) == len(results) and valid else 1


if __name__ == "__main__":
    raise SystemExit(main())

