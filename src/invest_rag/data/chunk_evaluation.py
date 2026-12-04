"""冻结来源定位银标与分块指标；报告整组留出，不把银标等同人工答案正确率。"""

import hashlib
import re

from invest_rag.data.corpus import SourcePage
from invest_rag.generation.context import excerpt

METRICS = [
    ("营业收入", ["营业收入", "营业总收入"], "营业收入是多少"),
    ("归母净利润", ["归属于上市公司股东的净利润", "归属于母公司股东的净利润"], "归母净利润是多少"),
    ("经营现金流", ["经营活动产生的现金流量净额"], "经营活动的现金净流入是多少"),
    ("每股收益", ["基本每股收益"], "基本每股收益是多少"),
    ("总资产", ["总资产", "资产总额"], "年末资产总额是多少"),
    ("研发投入", ["研发投入金额", "研发投入合计", "研发投入总额"], "研发投入金额是多少"),
]


def _pattern(labels):
    names = [r"\s*".join(map(re.escape, name)) for name in labels]
    return re.compile("(?:" + "|".join(names) + r")[ \t\r\n]*(?:[（(][^）)\n]{1,14}[）)])?\s*"
                      r"(?P<number>[-－]?\d[\d,，]*(?:\.\d+)?%?)")


def build_cases(pages):
    by_report: dict[str, list[SourcePage]] = {}
    for page in pages:
        by_report.setdefault(page.metadata["doc_id"], []).append(page)
    cases = []
    sampled: list[SourcePage] = []
    for identity, report in sorted(by_report.items()):
        report.sort(key=lambda p: p.page or 0)
        meta = report[0].metadata
        company, period = meta["company"], meta["period"]
        split = "holdout" if int(hashlib.sha256(company.encode()).hexdigest()[:8], 16) % 10 < 3 else "development"
        first = [p for p in report if (p.page or 0) <= 32]
        summary = [p for p in first if re.search(r"主要(?:会计|财务)数据|主要财务指标|财务概要", re.sub(r"\s+", "", p.text))]
        chosen: set[int | None] = set()
        for metric, labels, question in METRICS:
            pool = report if metric == "研发投入" else summary or first
            pattern = _pattern(labels)
            gold = []
            for page in pool:
                for match in pattern.finditer(page.text):
                    number = match.group("number")
                    if number in {"2022", "2023", "2024", "2025", "2026"}:
                        continue
                    gold.append({"page": page.page, "start": match.start(), "end": match.end(),
                                 "quote": match.group(), "number": number})
                    break
            if not gold:
                continue
            # 固定最早年度汇总表的数值；同数值的重复披露页也允许作为依据。
            reference = gold[0]["number"]
            gold = [g for g in gold if g["number"] == reference]
            chosen.update(g["page"] for g in gold)
            cases.append({"id": hashlib.sha256((identity + metric).encode()).hexdigest()[:16],
                          "doc_id": identity, "company": company, "period": period, "metric": metric,
                          "question": company + period + "年" + question + "？", "split": split,
                          "gold": gold, "source_url": meta["source_url"], "label_kind": "source-span silver label"})
        # 包含同报告关键词干扰页与分散的普通页，不能只在正确页上做自检索。
        distractors = sorted((p for p in report if p.page not in chosen),
                             key=lambda p: -sum(p.text.count(word) for word in ["营业收入", "净利润", "现金流", "研发"]))
        chosen.update(p.page for p in distractors[:4])
        chosen.update(report[i].page for i in [len(report) // 3, 2 * len(report) // 3])
        sampled.extend(p for p in report if p.page in chosen)
    if {c["doc_id"] for c in cases} != set(by_report):
        missing = sorted(set(by_report) - {c["doc_id"] for c in cases})
        raise ValueError(f"部分报告缺少可定位的验证题：{missing}")
    return cases, sampled


def score_case(case, hits):
    page_hit, row_hit, quote_hit, reciprocal = False, False, False, 0.0
    for rank, hit in enumerate(hits, 1):
        if hit.chunk.doc_id != case["doc_id"]:
            continue
        gold = [g for g in case["gold"] if g["page"] == hit.chunk.page]
        page_hit |= bool(gold)
        covers = any(hit.chunk.start <= g["start"] and hit.chunk.end >= g["end"] for g in gold)
        row_hit |= covers
        if covers and not reciprocal:
            reciprocal = 1 / rank
        quote = excerpt(case["question"], hit, [case["company"]])
        quote_hit |= any(g["quote"].strip() in quote for g in gold)
    return {"page_hit_at_3": int(page_hit), "row_hit_at_3": int(row_hit),
            "quote_hit_at_3": int(quote_hit), "row_mrr_at_3": reciprocal}
