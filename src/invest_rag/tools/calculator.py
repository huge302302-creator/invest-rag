"""只对已检索原文中的数字执行Decimal运算，不接受表达式或模型生成的数值。"""

import re
from decimal import Decimal, localcontext

NUMBER = re.compile(r"(?<![\dA-Za-z_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
SCALES = {"元": Decimal(1), "万元": Decimal(10000), "亿元": Decimal(100000000),
          "千元": Decimal(1000), "百万元": Decimal(1000000)}


def number_catalog(hits):
    rows = []
    for source, hit in enumerate(hits, 1):
        text = hit.chunk.parent_text or hit.chunk.text
        table_unit = "unknown"
        years: list[str] = []
        header_end = 0
        offset = 0
        number_index = 0
        for line in text.splitlines(keepends=True):
            declared = re.search(r"单位\s*[:：]\s*(?:人民币)?\s*(百万元|千元|万元|亿元|元|人|股|[%％])", line)
            if re.search(r"单位\s*[:：]", line):
                table_unit = declared[1].replace("％", "%") if declared else "unknown"
                years = []
            line_years = re.findall(r"(?<!\d)((?:19|20)\d{2})\s*年", line)
            if len(line_years) >= 2:
                years = line_years
                header_end = offset + len(line)
            elif offset - header_end > 250:
                years = []
            matches = list(NUMBER.finditer(line))
            label = line[:matches[0].start()] if matches else line
            row_unit = re.search(r"[（(]\s*(百万元|千元|万元|亿元|元|人|股|[%％])\s*[）)]", label)
            for column, match in enumerate(matches):
                raw = match[0]
                tail = line[match.end():]
                if re.fullmatch(r"(?:19|20)\d{2}", raw) and re.match(r"\s*年", tail):
                    continue
                suffix = re.match(r"[ \t]*(百万元|千元|万元|亿元|元|人|股|[%％])", tail)
                unit = row_unit[1] if row_unit else table_unit
                if suffix:
                    unit = suffix[1]
                if raw.endswith("%"):
                    unit = "%"
                start, end = offset + match.start(), offset + match.end()
                rows.append({"id": f"e{source}n{number_index}", "source": source, "literal": raw,
                             "start": start, "end": end, "unit": unit.replace("％", "%"),
                             "source_period": hit.chunk.period,
                             "column_period": years[column] if column < len(years) <= len(matches) else None,
                             "context": text[max(0, start - 160):end + 60]})
                number_index += 1
            offset += len(line)
    return rows


def calculate(operation, left, right, catalog, allowed_periods=None):
    by_id = {item["id"]: item for item in catalog}
    if left not in by_id or right not in by_id:
        raise ValueError("计算操作数不属于已检索数字")
    a, b = by_id[left], by_id[right]
    if allowed_periods is not None:
        allowed = [allowed_periods] if isinstance(allowed_periods, str) else allowed_periods
        if any(item.get("column_period") is not None and item["column_period"] not in allowed for item in [a, b]):
            raise ValueError("数字列年度不在原问题范围，请选择目标年度的数字ID")
    unit_a, unit_b = a["unit"], b["unit"]
    av = Decimal(a["literal"].replace(",", "").rstrip("%"))
    bv = Decimal(b["literal"].replace(",", "").rstrip("%"))
    if unit_a in SCALES and unit_b in SCALES:
        av, bv, unit = av * SCALES[unit_a], bv * SCALES[unit_b], "元"
    elif unit_a == unit_b and unit_a != "unknown":
        unit = unit_a
    else:
        raise ValueError("计算单位未知或不兼容")
    with localcontext() as context:
        context.prec = 28
        if operation == "subtract":
            value = av - bv
        elif operation == "add":
            value = av + bv
        elif operation in {"ratio", "percent_change"}:
            if bv == 0:
                raise ValueError("计算分母为零")
            value = av / bv if operation == "ratio" else (av - bv) / bv * 100
            unit = "倍" if operation == "ratio" else "%"
        else:
            raise ValueError("计算运算不在白名单")
    if not value.is_finite() or abs(value) > Decimal("1e30"):
        raise ValueError("计算结果超出支持范围")
    return {"operation": operation, "left": a, "right": b,
            "value": format(value.normalize(), "f"), "unit": unit,
            "protocol": "deterministic Decimal result derived from cited literals; not a report quotation"}
