"""在已载入且受主体约束的报告中定位单位与续表表头，不拼接跨页原文。"""

import hashlib
import re
from dataclasses import replace

from invest_rag.core.models import Chunk, Hit
from invest_rag.guardrails.injection import scan_document

MONEY = r"(?:百万元|千元|万元|亿元|元)"
UNIT = re.compile(r"单位\s*[:：]\s*(?:人民币)?\s*" + MONEY)
INLINE_UNIT = re.compile(r"\d[\d,.]*\s*" + MONEY + r"|[（(]\s*" + MONEY + r"\s*[）)]")
GLOBAL_UNIT = re.compile(r"除[^。]{0,35}(?:说明|注明)[^。]{0,80}人民币\s*(百万元|千元|万元|亿元|元)\s*为单位")
STATEMENT = re.compile(r"(?m)^\s*(?:\d+[、.．]\s*)?(?:合并|母公司)(?:利润表|资产负债表|现金流量表)\s*$")
YEARS = re.compile(r"20\d{2}\s*年(?:度)?")


def has_money_unit(text):
    return bool(UNIT.search(text) or INLINE_UNIT.search(text) or GLOBAL_UNIT.search(text))


def currency_question(question):
    return (any(metric in question for metric in ["营业收入", "营业总收入", "净利润", "研发投入", "研发费用", "现金流量净额"])
            and not any(term in question for term in ["占比", "比例", "利润率", "收益率", "增长率", "增幅", "多少倍"]))


def report_pages(hit, stores):
    """仅读取内存中的索引，禁止根据引用中的路径重新打开任意文件。"""
    pages: dict[int, dict[str, Chunk]] = {}
    for store in stores:
        for chunk in store.chunks:
            if (chunk.company, chunk.period, chunk.source_url, chunk.source_type) != (
                    hit.chunk.company, hit.chunk.period, hit.chunk.source_url, hit.chunk.source_type):
                continue
            if hit.chunk.source_type == "web" and chunk.doc_id != hit.chunk.doc_id:
                continue
            if chunk.page is not None:
                pages.setdefault(chunk.page, {})[chunk.parent_text or chunk.text] = chunk
    # 同一页有互相不一致的文本版本时不替模型猜哪份有效。
    return {page: next(iter(texts.values())) for page, texts in pages.items() if len(texts) == 1}


def header_evidence(chunk, start, end, reason):
    parent = chunk.parent_text or chunk.text
    quote = parent[start:end].strip()
    start = parent.find(quote, start, end)
    identity = f"{chunk.id}:table-context:{start}:{start + len(quote)}"
    header = replace(chunk, id=hashlib.sha256(identity.encode()).hexdigest()[:24],
                     text=quote, start=start, end=start + len(quote), section="表格单位与表头依据")
    return {"hit": Hit(header, 0, 0, 0, 0), "quote": quote, "reason": reason}


def adjacent_table_title(hit, row, metric, store):
    """数值行位于页首续表时，只接受同一文档上一页末尾独立的章节标题。"""
    chunk = hit.chunk
    if not chunk.page or not metric or not row:
        return None
    text = chunk.parent_text or chunk.text
    prefix, found, _ = text[:600].partition(row)
    if not found or metric in text or not UNIT.search(prefix) or "项目" not in prefix:
        return None
    if re.search(r"(?m)^\s*[一二三四五六七八九十\d]+[、．]", prefix):
        return None
    previous = report_pages(hit, [store]).get(chunk.page - 1)
    if previous is None or previous.doc_id != chunk.doc_id:
        return None
    parent = previous.parent_text or previous.text
    title = re.search(r"(?m)^\s*[一二三四五六七八九十\d]+[、．][^\n]{1,70}\s*"
                      r"(?:√适用\s*□不适用\s*)?\Z", parent)
    if title and metric in title[0] and not scan_document(parent):
        return header_evidence(previous, title.start(), title.end(), "adjacent_table_title")["hit"]
    return None


def resolve_table_context(hit, quote, question, stores):
    """只支持紧邻的明确续表头及财务报表范围声明；证据不明时保留缺失。"""
    if hit.chunk.source_type == "quote" or not currency_question(question):
        return {"headers": [], "missing": []}
    unit_known = has_money_unit(quote)
    pages = report_pages(hit, stores)
    page = hit.chunk.page
    parent = hit.chunk.parent_text or hit.chunk.text
    if page is None:
        return {"headers": [], "missing": [] if unit_known else ["currency_unit"]}
    # 续表要求当前页前段有数值，前页末尾是完整表名、单位及两列年度。
    previous = pages.get(page - 1)
    if previous and re.search(r"\d[\d,]*\.\d+", parent[:350]):
        text = previous.parent_text or previous.text
        titles = list(STATEMENT.finditer(text))
        if titles:
            title = titles[-1]
            tail = text[title.start():]
            tail_unit = UNIT.search(tail)
            year_lines = [line for line in tail.splitlines() if len(YEARS.findall(line)) >= 2]
            # 数据行已经开始、当前页已开始新表、或年度不含目标期，均不继承。
            target_year = hit.chunk.period
            before_amount = re.split(r"\d[\d,]*\.\d+", parent, maxsplit=1)[0]
            if (len(tail) <= 400 and tail_unit and year_lines
                    and any(target_year in line for line in year_lines)
                    and not re.search(r"\d[\d,]*\.\d+", tail)
                    and not STATEMENT.search(before_amount)
                    and not re.search(r"财务报表.{0,15}注释|分部信息", before_amount)
                    and not scan_document(text)):
                # 单位已经在引文内时，仅在年度表头缺失且单位一致时补引。
                quote_unit = UNIT.search(quote)
                if unit_known and (len(YEARS.findall(quote)) >= 2 or quote_unit is None
                                   or re.sub(r"\s+", "", quote_unit[0]) != re.sub(r"\s+", "", tail_unit[0])):
                    return {"headers": [], "missing": []}
                return {"headers": [header_evidence(previous, title.start(), len(text), "adjacent_statement_header")], "missing": []}
    if unit_known:
        return {"headers": [], "missing": []}
    # 截窗遗漏本页紧邻表头时，补引本页的真实连续段落；不把单位写进金额原文。
    quote_start = parent.find(quote)
    preceding_units = list(UNIT.finditer(parent[:max(0, quote_start)]))
    if preceding_units:
        unit = preceding_units[-1]
        between = parent[unit.end():quote_start]
        if (0 <= quote_start - unit.start() <= 350 and not STATEMENT.search(between)
                and not re.search(r"\d[\d,]*\.\d+", between) and not scan_document(parent)):
            start = parent.rfind("\n", 0, unit.start()) + 1
            return {"headers": [header_evidence(hit.chunk, start, quote_start, "same_page_table_header")], "missing": []}
    # 远距离单位只接受“编制本财务报表…除特别说明外…”声明，且当前页明确处于财务报表注释。
    if not re.search(r"财务报表.{0,15}注释", parent[:260]):
        return {"headers": [], "missing": ["currency_unit"]}
    declarations: list[tuple[int, str, dict]] = []
    for number, chunk in pages.items():
        if number > page:
            continue
        text = chunk.parent_text or chunk.text
        for match in GLOBAL_UNIT.finditer(text):
            before = text[max(0, match.start() - 180):match.start()]
            if "编制本财务报表" in before and not scan_document(text):
                start = text.rfind("\n", 0, match.start()) + 1
                end = text.find("。", match.end())
                end = end + 1 if 0 <= end - match.end() <= 150 else match.end()
                declarations.append((number, match[1], header_evidence(chunk, start, end, "financial_statement_unit_declaration")))
    if declarations and len({unit for _, unit, _ in declarations}) == 1:
        return {"headers": [max(declarations, key=lambda entry: entry[0])[2]], "missing": []}
    return {"headers": [], "missing": ["ambiguous_unit" if declarations else "currency_unit"]}
