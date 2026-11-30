"""词面层：别名归一、jieba 分词、停用词、问题实词（覆盖率用）。BM25 打分在 fusion.py。"""

import logging
import re

import jieba

jieba.setLogLevel(logging.ERROR)
STOP = {"中", "包含", "介绍", "告诉", "我们"} | set(
    "的 了 是 在 和 与 及 为 对 请 问 多少 什么 如何 有 哪些 怎么 一下 说明 分别 是否 可以 进行 只 看 根据 报告 年报 年度 公司 股份 有限 有限公司 全文 情况 相关 截至 其中 年 元 亿元 万元 人民币 那 呢 吗 啊 吧 呀".split()
)
ALIASES = {
    "营收": "营业收入",
    "营业额": "营业收入",
    "归母净利润": "归属于上市公司股东的净利润",
    "ROE": "净资产收益率",
    "EPS": "每股收益",
}
COMPARE_FILLER = set(
    "对比 比较 相比 相较 差异 区别 哪个 哪只 哪家 更多 更少 更大 更小 更高 更低 分别 变化 趋势 同比 环比 有多 "
    "哪 个 更 多 大 小 高 低 有".split()
)
PERIOD_PATTERN = re.compile(r"(?<!\d)(20\d{2}(?:Q[1-4]|H[12])?)(?!\d)")


def normalize(text):
    for a, b in ALIASES.items():
        text = text.replace(a, b)
    return text.lower()


def tokens(text):
    return [
        t
        for t in jieba.lcut(normalize(text))
        if t.strip() and re.search(r"[\w\u4e00-\u9fff]", t) and t not in STOP
    ]


def content_terms(query, companies=()):
    query = normalize(query)
    for c in sorted(companies, key=len, reverse=True):
        query = query.replace(c, "")
    query = re.sub(r"20\d{2}", "", query)
    # 比较句式词不承载指标信息，不计入覆盖率，否则“哪个更多/相比变化”会把门控分拉低。
    return set(tokens(query)) - COMPARE_FILLER


def coverage(query, text, companies=()):
    terms = content_terms(query, companies)
    target = normalize(text)
    return sum(term in target for term in terms) / len(terms) if terms else 0.0


def mentioned_companies(query, companies):
    return [c for c in companies if c in query or (c == "贵州茅台" and "茅台" in query)]


def mentioned_periods(query):
    return sorted(set(PERIOD_PATTERN.findall(query)))
