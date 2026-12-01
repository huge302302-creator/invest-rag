"""用真实本地检索复测对标任务。输出 JSON，可保存成不同版本的快照。"""

import json
import re
import sys
from datetime import datetime, timezone

from invest_rag.interfaces.cli import load_service

# status、预期公司/报告期和精确数值共同定义最低验收条件。
# 这是诊断集。单位、列序、引文是否支持结论，仍需查看答案。
CASES = [
    ("single", "贵州茅台2024年的营业收入是多少？", "answered", [("贵州茅台", "2024")], ["170899152276.34"]),
    (
        "paired",
        "贵州茅台2023年和比亚迪2024年的基本每股收益分别是多少？",
        "answered",
        [("贵州茅台", "2023"), ("比亚迪", "2024")],
        ["59.49", "13.84"],
    ),
    (
        "paired_paraphrase",
        "分别列出贵州茅台2023年和比亚迪2024年的基本每股收益。",
        "answered",
        [("贵州茅台", "2023"), ("比亚迪", "2024")],
        ["59.49", "13.84"],
    ),
    (
        "arithmetic",
        "贵州茅台2023年和2024年的营业收入相差多少亿元？请保留两位小数。",
        "answered",
        [("贵州茅台", "2024")],
        ["232.06"],
    ),
    ("unknown", "华为的营业收入是多少？", "insufficient_evidence", [], []),
    (
        "missing_report",
        "请仅使用贵州茅台和比亚迪各自的2023年、2024年年报，对比四份年报的基本每股收益。",
        "insufficient_evidence",
        [],
        [],
    ),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    service = load_service()
    observations = []
    for case_id, question, status, pairs, values in CASES:
        response = service.ask(question, enable_llm=False)
        chunks = [source["chunk"] for source in response.sources]
        returned_pairs = {(c["company"], c["period"]) for c in chunks}
        text = response.answer.replace(",", "").replace("，", "")
        checks = {
            "status": response.status == status,
            "required_sources": set(pairs).issubset(returned_pairs),
            "answer_contains_values": all(
                re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d.])", text) for v in values
            ),
        }
        observations.append(
            dict(
                id=case_id,
                question=question,
                expected_status=status,
                required_source_pairs=pairs,
                required_values=values,
                status=response.status,
                filters=response.trace.get("filters"),
                source_ids=[c["doc_id"] for c in chunks],
                answer=response.answer,
                checks=checks,
                passed=all(checks.values()),
            )
        )
    manifest = service.store.manifest
    print(
        json.dumps(
            dict(
                run_at=datetime.now(timezone.utc).isoformat(),
                mode="local_extractive",
                corpus_fingerprint=manifest["corpus_fingerprint"],
                model_signature=manifest["model_signature"],
                passed=sum(case["passed"] for case in observations),
                total=len(observations),
                cases=observations,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
