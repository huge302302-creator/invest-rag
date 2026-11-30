"""超限压缩：确定性抽取式摘要（保留主体、报告期、结论要点），不调用 LLM。

风险说明：抽取式压缩可能丢细节，因此窗口内保留原文轮次，摘要只补充更早的主体与结论；
E9 会检查压缩触发后主体指代是否仍正确。
"""


def compact(turns):
    if not turns:
        return ""
    lines = ["更早轮次摘要（已压缩，仅保留主体与结论要点）："]
    for t in turns:
        who = "/".join(t.companies) or "未指定主体"
        when = "/".join(t.periods) or "未指定报告期"
        lines.append(f"- T{t.index} {t.resolved_question[:40]} → {who} · {when} · {t.status}：{t.answer_head[:80]}")
    return "\n".join(lines)
