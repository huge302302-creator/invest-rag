"""问题分流：DIRECT / FACTUAL / FILTER / COMPARE / REFUSE。

确定性规则（无 LLM、无随机性），同一问题必然得到同一路由，便于复现与审计。
- DIRECT：概念定义且命中内置术语表，且不带公司/报告期 → 不检索，直答并标注“非入库报告”。
- COMPARE：≥2 个公司或 ≥2 个报告期，或含比较词 → 多目标检索（每个 公司×报告期 组合各取证据）。
- FILTER：带显式条件（界面过滤、只看/仅看/限定）且为单目标 → 元数据预过滤后检索。
- FACTUAL：其余单点事实 → 单轮混合检索。
- REFUSE：越权/注入（复用 scope 与 injection 规则）。
"""

import re
from dataclasses import dataclass, field

from .injection import input_injection_reason
from .scope import policy_reason

STRATEGIES = ("DIRECT", "FACTUAL", "FILTER", "COMPARE", "REFUSE")

# 通用会计/金融概念，口径说明以年报常用定义为准；非入库报告原文，回答时明确标注。
GLOSSARY = {
    "roe": "净资产收益率（ROE）",
    "净资产收益率": "净资产收益率（ROE）",
    "毛利率": "毛利率",
    "营业收入": "营业收入",
    "营收": "营业收入",
    "归母净利润": "归母净利润",
    "净利润": "净利润",
    "每股收益": "每股收益（EPS）",
    "eps": "每股收益（EPS）",
    "资产负债率": "资产负债率",
    "经营现金流": "经营现金流",
    "研发投入": "研发投入",
    "研发费用": "研发费用",
    "市盈率": "市盈率",
}
DEFINITIONS = {
    "净资产收益率（ROE）": "净利润 ÷ 平均净资产，衡量股东权益的盈利效率；年报分“加权平均”与“摊薄”等口径，跨公司比较需统一口径。",
    "毛利率": "（营业收入 − 营业成本）÷ 营业收入，反映产品或服务本身的基础盈利空间，不含期间费用。",
    "营业收入": "企业日常经营活动形成的收入总额；年报中与含利息收入等的“营业总收入”是不同科目，引用时需看表头。",
    "归母净利润": "归属于上市公司股东的净利润，即扣除少数股东损益后属于母公司股东的部分。",
    "净利润": "利润总额扣除所得税费用后的金额，包含少数股东损益；归母净利润是其中属于母公司股东的部分。",
    "每股收益（EPS）": "净利润 ÷ 发行在外股数；分基本每股收益与稀释每股收益两种口径。",
    "资产负债率": "总负债 ÷ 总资产，衡量杠杆水平；金融类公司该指标天然偏高，不宜直接跨行业比较。",
    "经营现金流": "经营活动产生的现金流量净额，反映主营业务实际创造的现金，与账面净利润可能明显背离。",
    "研发投入": "报告期内用于研发活动的支出总额，可能部分资本化；与利润表科目“研发费用”不完全相同。",
    "研发费用": "利润表中的费用化研发支出；研发投入中未资本化的部分计入此处。",
    "市盈率": "股价 ÷ 每股收益（或总市值 ÷ 净利润）；本项目不提供实时股价，无法计算当前市盈率。",
}
CONCEPT_PATTERN = re.compile(r"什么是|是什么意思|是什么|何为|定义|含义|解释一下|解释|怎么理解|有什么区别|区别是什么")
COMPARE_PATTERN = re.compile(r"对比|比较|相比|相较|差异|区别|哪个更|谁更|更高|更低|分别|变化|增长|下降|减少|趋势|同比|环比")
RESTRICT_PATTERN = re.compile(r"只看|仅看|只限|仅限|限定|只要|只考虑|只查|仅查")
PERIOD_PATTERN = re.compile(r"(?<!\d)(20\d{2}(?:Q[1-4]|H[12])?)(?!\d)")


@dataclass
class Route:
    strategy: str
    reason: str
    companies: list[str] = field(default_factory=list)
    periods: list[str] = field(default_factory=list)
    filters: dict = field(default_factory=dict)
    glossary: list[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "strategy": self.strategy,
            "reason": self.reason,
            "companies": self.companies,
            "periods": self.periods,
            "glossary": self.glossary,
        }


def mentioned_companies(query, companies):
    return [c for c in companies if c in query or (c == "贵州茅台" and "茅台" in query)]


def mentioned_periods(query):
    return sorted(set(PERIOD_PATTERN.findall(query)))


def glossary_terms(query):
    lower = query.lower()
    found = []
    for key, term in GLOSSARY.items():
        if key in lower and term not in found:
            found.append(term)
    return found


class Router:
    def __init__(self, companies):
        self.companies = sorted(companies)

    def route(self, question, filters=None):
        filters = {k: v for k, v in (filters or {}).items() if v}
        companies = mentioned_companies(question, self.companies)
        for value in filters.get("company", []) if isinstance(filters.get("company"), list) else [filters.get("company")]:
            if value and value not in companies:
                companies.append(value)
        companies.sort(key=lambda c: question.find(c) if c in question else len(question))  # 按提问顺序
        periods = mentioned_periods(question)
        for value in filters.get("period", []) if isinstance(filters.get("period"), list) else [filters.get("period")]:
            if value and value not in periods:
                periods.append(value)
        base = dict(companies=companies, periods=periods, filters=filters)

        reason = policy_reason(question) or input_injection_reason(question)
        if reason:
            return Route("REFUSE", "policy_or_injection", **base)

        terms = glossary_terms(question)
        if CONCEPT_PATTERN.search(question) and terms and not companies and not periods and not filters:
            return Route("DIRECT", f"glossary:{'+'.join(terms)}", glossary=terms, **base)

        if len(companies) >= 2 or len(periods) >= 2 or COMPARE_PATTERN.search(question):
            scope = f"{len(companies)}c×{len(periods)}p" if companies or periods else "compare_words"
            return Route("COMPARE", f"compare:{scope}", **base)

        if filters or RESTRICT_PATTERN.search(question):
            return Route("FILTER", "explicit_filter" if filters else "restrict_words", **base)

        return Route("FACTUAL", "single_target" if companies or periods else "no_entities", **base)


def glossary_answer(terms):
    lines = ["通用概念解释（来自内置术语表，非入库报告原文，无可引用出处）："]
    for term in terms:
        lines.append(f"\n{term}：{DEFINITIONS[term]}")
    lines.append("\n如需具体公司的数据，请带上公司名与报告期提问。")
    return "\n".join(lines)
