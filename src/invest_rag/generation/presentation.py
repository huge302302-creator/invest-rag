"""确定性展示已校验引文与计算账本；不推断或重写财务事实。"""

from decimal import Decimal

from invest_rag.core.config import DISCLAIMER

OPERATIONS = {"subtract": "差额", "add": "合计", "ratio": "比例", "percent_change": "增长率"}
SYMBOLS = {"subtract": "−", "add": "+", "ratio": "÷", "percent_change": "相对变化"}
SOURCE_LABELS = {"report": "本地报告", "local": "本地报告", "web": "联网报告", "quote": "行情快照"}


def render_multi_answer(sources, calculations, definitions, context_links=()):
    by_number = {s["citation"]: s for s in sources}
    lines = ["以下为可核对的原文证据，保留报告中的单位与口径："]
    for source in sources:
        chunk = source["chunk"]
        label = SOURCE_LABELS.get(chunk["source_type"], chunk["source_type"])
        lines += [f"\n[{source['citation']}] {chunk['company']} · {chunk['period']} · {label}",
                  f"《{chunk['title']}》 · PDF第{chunk['page']}页" if chunk["source_type"] != "quote" else chunk["title"]]
        if chunk.get("fetched_at"):
            lines.append(f"抓取时间：{chunk['fetched_at']}")
        lines.append(source["excerpt"])
    for link in context_links:
        lines.append(f"\n单位与表头依据：数值引文 [{link['value_citation']}] 对应补充引文 [{link['context_citation']}]。")
    for item in calculations:
        def operand(side):
            number = item[side]
            chunk = by_number[number["source"]]["chunk"]
            return f"{chunk['company']} {chunk['period']}年 {number['literal']} {number['unit']} [{number['source']}]"
        value = format(Decimal(item["value"]), ",f")
        formula = f"{operand('left')} {SYMBOLS[item['operation']]} {operand('right')}"
        if item["operation"] == "percent_change":
            formula = f"({operand('left')} − {operand('right')}) ÷ {operand('right')} × 100%"
        lines += [f"\n计算结果（派生值，非报告原文）：{OPERATIONS[item['operation']]}为 {value} {item['unit']}。",
                  f"计算依据：{formula}。"]
    lines.extend("\n" + definition for definition in definitions)
    lines.append("\n" + DISCLAIMER)
    return "\n".join(lines)
