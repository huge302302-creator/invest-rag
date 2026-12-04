"""忠实度：引文必须是连续原文子串（防捏造），且引文内容要能支撑问题（充分性）。

充分性定义（可审计）：问题中的指标锚点（如“营业收入”）必须出现在引文中；其余实词覆盖率 ≥ min_support。
只做词面核对，不判断语义正确——这是下界检查，不是充分证明。
"""

import re

from invest_rag.retrieval.lexical import content_terms, normalize
from invest_rag.retrieval.personnel import ROLES, facts, identity_role

METRICS = [
    *ROLES,
    "经营活动产生的现金流量净额",
    "加权平均净资产收益率",
    "基本每股收益",
    "营业总收入",
    "营业收入",
    "研发投入合计",
    "研发投入金额",
    "研发人员",
    "研发投入",
    "研发费用",
    "现金红利",
    "销售收入",
    "毛利率",
    "资金来源",
    "所得税影响额",
    "公允价值",
]


def validate_selections(payload, hits):
    if not isinstance(payload, dict) or not isinstance(payload.get("evidence"), list):
        raise ValueError("LLM 输出结构无效")
    evidence = payload["evidence"]
    if not evidence or len(evidence) > 6:
        raise ValueError("证据数量无效")
    selected = []
    for item in evidence:
        if not isinstance(item, dict) or type(item.get("source")) is not int:
            raise ValueError("引用格式无效")
        number, quote = item["source"], item.get("quote")
        if not 1 <= number <= len(hits) or not isinstance(quote, str) or len(quote.strip()) < 8:
            raise ValueError("引用范围或原文长度无效")
        # 逐字匹配，防止模型捏造数字、拼接句子、生成不存在的引文。
        if quote not in (hits[number - 1].chunk.parent_text or hits[number - 1].chunk.text):
            raise ValueError("引文无法在证据中定位")
        selected.append((number, quote.strip()))
    return selected


def anchor_of(question: str) -> str:
    compact = normalize(question).replace(" ", "")
    anchors = [metric for metric in METRICS if metric in compact]
    return max(anchors, key=len) if anchors else ""


def sufficiency(question, quotes, companies=(), min_support=0.5):
    terms = content_terms(question, companies)
    # PDF 常在会计科目中间换行；只在每段真实引文内消除排版空白，不能跨引用拼接指标。
    compact_quotes = [re.sub(r"\s+", "", normalize(q)) for q in quotes]
    missing = sorted(t for t in terms if not any(re.sub(r"\s+", "", t) in q for q in compact_quotes))
    anchor = anchor_of(question)
    anchor_missing = bool(anchor) and not any(anchor in q for q in compact_quotes)
    role = identity_role(question)
    identity_missing = bool(role) and not any(facts(q, role) for q in quotes)
    coverage = 1 - len(missing) / len(terms) if terms else 1.0
    sufficient = not anchor_missing and not identity_missing and coverage >= min_support
    return {
        "sufficient": sufficient,
        "coverage": round(coverage, 3),
        "missing": missing[:8],
        "anchor_missing": anchor_missing,
        "identity_missing": identity_missing,
    }
