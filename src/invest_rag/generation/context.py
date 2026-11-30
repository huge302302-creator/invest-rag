"""证据上下文：小块召回、大块提供证据；超长时按指标锚点选窗，保留财务表格的表头、单位与对比年度。"""

import re

from invest_rag.guardrails.faithfulness import METRICS
from invest_rag.retrieval.lexical import content_terms, normalize


def excerpt(question, hit, companies, limit=900):
    text = hit.chunk.parent_text or hit.chunk.text
    if len(text) <= limit:
        return text.strip()
    terms = content_terms(question, companies)
    metrics = METRICS
    compact_query = re.sub(r"\s+", "", normalize(question))
    anchors = [metric for metric in metrics if metric in compact_query]
    longest = max(anchors, key=len) if anchors else ""
    lines = text.splitlines(keepends=True)
    candidates = []
    position = 0
    for i, line in enumerate(lines):
        window = "".join(lines[i : i + 3])
        compact = re.sub(r"\s+", "", normalize(window))
        lexical = sum(term in compact for term in terms) / max(1, len(terms))
        raw_window = re.sub(r"\s+", "", window.lower())
        raw_line = re.sub(r"\s+", "", line.lower())
        exact = 6 if longest and longest in raw_window else 0
        if longest and raw_line.startswith(longest):
            exact += 2
        numeric = 0.5 if re.search(r"\d[\d,]*\.\d+|\d{3,}", line) else 0
        candidates.append((lexical + exact + numeric, position))
        position += len(line)
    center = max(candidates, key=lambda item: item[0])[1] if candidates else 0
    start = max(0, min(center - 180, len(text) - limit))
    return text[start : start + limit].strip()
