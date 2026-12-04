"""证据上下文：小块召回、大块提供证据；超长时按指标锚点选窗，保留财务表格的表头、单位与对比年度。"""

import re

from invest_rag.guardrails.faithfulness import METRICS
from invest_rag.retrieval.financial import best_financial_row, intent
from invest_rag.retrieval.lexical import content_terms, normalize, requested_row, table_labels
from invest_rag.retrieval.personnel import facts, identity_role


def excerpt(question, hit, companies, limit=900):
    if hit.chunk.section == "表格单位与表头依据":
        return hit.chunk.text
    text = hit.chunk.parent_text or hit.chunk.text
    if len(text) <= limit:
        return text.strip()
    role = identity_role(question)
    positions = facts(text, role) if role else []
    if positions:
        start = max(0, min(positions[0].start() - 180, len(text) - limit))
        return text[start:start + limit].strip()
    requested = intent(question)
    if requested:
        priority, center = best_financial_row(text, requested, question)
        if priority:
            start = max(0, min(center - 180, len(text) - limit))
            return text[start:start + limit].strip()
    terms = content_terms(question, companies)
    metrics = METRICS
    compact_query = re.sub(r"\s+", "", normalize(question))
    anchors = [metric for metric in metrics if metric in compact_query]
    longest = max(anchors, key=len) if anchors else ""
    row = requested_row(question, companies)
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
        if row in table_labels(line):
            exact += 10
        if longest and raw_line.startswith(longest):
            exact += 2
        numeric = 0.5 if re.search(r"\d[\d,]*\.\d+|\d{3,}", line) else 0
        candidates.append((lexical + exact + numeric, position))
        position += len(line)
    center = max(candidates, key=lambda item: item[0])[1] if candidates else 0
    start = max(0, min(center - 180, len(text) - limit))
    return text[start : start + limit].strip()
