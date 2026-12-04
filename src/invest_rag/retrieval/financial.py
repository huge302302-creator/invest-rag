"""按问题口径优先年度汇总/合并报表；只定位原文行，不读取评测标签或推断数值。"""

import bisect
import re

from invest_rag.retrieval.lexical import normalize

FIELDS = {
    "revenue": (["营业收入", "营业总收入"], ["营业收入", "营业总收入", "营收"]),
    "profit": (["归属于上市公司股东的净利润", "归属于母公司股东的净利润"],
               ["归母净利润", "归属于上市公司股东的净利润", "归属于母公司股东的净利润"]),
    "cashflow": (["经营活动产生的现金流量净额"],
                 ["经营活动产生的现金流量净额", "经营活动的现金净流入", "经营现金流", "经营活动现金净流量"]),
    "eps": (["基本每股收益"], ["基本每股收益"]),
    "assets": (["总资产", "资产总额"], ["总资产", "资产总额"]),
    "research": (["研发投入金额", "研发投入合计", "研发投入总额"],
                 ["研发投入金额", "研发投入", "研发经费"]),
}


def _spaced(value):
    return r"\s*".join(map(re.escape, value))


PATTERNS = {field: re.compile("(?P<label>" + "|".join(_spaced(label) for label in labels) +
            r")\s*(?:[（(][^）)\n]{1,14}[）)])?\s*(?:为|达到|达)?\s*(?P<value>[-－]?\d[\d,，]*(?:\.\d+)?)")
            for field, (labels, _) in FIELDS.items()}
REGIONS = [
    (re.compile(r"主要(?:会计|财务)数据|主要财务指标|财务概要|财务摘要|财务数据摘要"), "summary"),
    (re.compile(r"合并\s*(?:利润表|资产负债表|现金流量表)"), "consolidated"),
    (re.compile(r"母公司\s*(?:利润表|资产负债表|现金流量表)"), "parent"),
    (re.compile(r"(?<!合并)(?<!母公司)(?:利润表|资产负债表|现金流量表)"), "standalone"),
    (re.compile(r"分季度(?:主要(?:会计|财务)(?:数据|指标))?|第一季度\s+第二季度"), "quarterly"),
]


def intent(question):
    compact = re.sub(r"\s+", "", normalize(question))
    if any(word in compact for word in ["子公司", "分部", "分产品", "分行业", "占比", "比重", "比例", "增长率",
                                       "收益率", "负债率", "毛利率", "资本化", "费用化", "扣非", "扣除非经常性",
                                       "季度", "半年"]):
        return None
    found = [field for field, (_, aliases) in FIELDS.items() if any(normalize(a) in compact for a in aliases)]
    scoped = compact.replace("归属于母公司股东", "")
    if len(found) != 1 or ("母公司" in scoped and "合并" in scoped):
        return None
    # 产品限定等复杂口径仍交给原有混合检索，不强制采用公司年度总额。
    if found[0] == "revenue":
        qualifier = re.search(r"([\u4e00-\u9fff]{2,12})的营业收入", compact)
        if qualifier and qualifier[1] not in {"年度", "本年度", "报告期", "公司", "本公司", "集团", "本集团", "今年", "当年"}:
            return None
    return found[0], "parent" if "母公司" in scoped else "group"


def region_events(text):
    matches = [(m.start(), m.end(), kind) for pattern, kind in REGIONS for m in pattern.finditer(text)]
    named = [(start, end) for start, end, kind in matches if kind in {"parent", "consolidated", "quarterly"}]
    return sorted((start, kind) for start, _, kind in matches
                  if kind not in {"standalone", "summary"} or not any(a <= start < b for a, b in named))


def scope_weights(scope):
    return ({"parent": 8, "standalone": 6, "other": 1} if scope == "parent" else
            {"summary": 8, "consolidated": 6, "other": 2, "standalone": 1})


def best_financial_row(text, requested, question):
    """Return the best in-scope value row and its position in the original page."""
    field, scope = requested
    matches = list(PATTERNS[field].finditer(text))
    if not matches:
        return 0, 0
    events = region_events(text)
    positions = [start for start, _ in events]
    weights = scope_weights(scope)
    best = (0, False)
    center = 0
    query = normalize(question)
    for match in matches:
        i = bisect.bisect_right(positions, match.start()) - 1
        score = weights.get(events[i][1] if i >= 0 else "other", 0)
        # 同一表区分营业收入/营业总收入等相近行名，优先用户指定的科目。
        key = (score, re.sub(r"\s+", "", match["label"]) in query)
        if score and key > best:
            best, center = key, match.start()
    return best[0], center


class FinancialRows:
    def __init__(self, chunks):
        pages: dict[tuple, list[int]] = {}
        for i, chunk in enumerate(chunks):
            key = chunk.doc_id, chunk.page, chunk.parent_text or chunk.text
            pages.setdefault(key, []).append(i)
        self.rows: dict[str, dict[int, set[str]]] = {field: {} for field in FIELDS}
        for (_, _, text), indices in pages.items():
            compact = re.sub(r"\s+", "", text)
            events = region_events(text)
            positions = [position for position, _ in events]
            for field, (labels, _) in FIELDS.items():
                if not any(label in compact for label in labels):
                    continue
                for match in PATTERNS[field].finditer(text):
                    event = bisect.bisect_right(positions, match.start()) - 1
                    kind = events[event][1] if event >= 0 else "other"
                    for index in indices:
                        chunk = chunks[index]
                        if chunk.start <= match.start() and chunk.end >= match.end():
                            self.rows[field].setdefault(index, set()).add(kind)

    def preferred(self, question, eligible):
        requested = intent(question)
        if requested is None:
            return {}
        field, scope = requested
        weights = scope_weights(scope)
        rows = {i: max(weights.get(kind, 0) for kind in self.rows[field].get(row, []))
                for i, row in enumerate(eligible) if row in self.rows[field]}
        rows = {i: priority for i, priority in rows.items() if priority > 0}
        if not rows:
            return {}
        best = max(rows.values())
        return {i: score for i, score in rows.items() if score == best}
