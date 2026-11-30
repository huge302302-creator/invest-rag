"""从真实运行 JSON 生成阅读版报告，不录入预期提升。"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(value):
    return f"{value:.1%}"


def main():
    results = json.loads((ROOT / "reports/evaluation.json").read_text(encoding="utf-8"))
    experiments = json.loads((ROOT / "reports/experiments.json").read_text(encoding="utf-8"))
    answers = json.loads((ROOT / "reports/answers.json").read_text(encoding="utf-8"))
    run_at = datetime.fromisoformat(results["created_at"]).astimezone(timezone(timedelta(hours=8)))
    lines = [
        "# 实测评测报告",
        "",
        f"运行时间：{run_at:%Y-%m-%d %H:%M:%S}（Asia/Shanghai）。原始时间戳、模型签名及语料指纹保存在 `reports/evaluation.json`。",
        "",
        "## 实验条件",
        "",
        "- 三份公开年报，30 个页级摘录；默认 500 字符分块、100 字符重叠，共 98 个子块。",
        "- 真实 BGE-small-zh-v1.5、CPU、512 维、L2 归一化；FAISS 精确内积检索。",
        "- 双路各召回最多 20 条；Top-3；RRF k=60；MMR λ=0.8。",
        "- 默认门控：稠密相似度 ≥0.48，问题词面覆盖率 ≥0.45；两个条件同时满足。",
        "- 自建检索集 30 条：25 条事实、2 条显式过滤、3 条多文档对比。门控开发集 12 条，拒答回归集 13 条。",
        "- 本报告未调用外部 LLM，使用证据摘录模式。重复运行复用嵌入/查询缓存，耗时不作为冷启动延迟结论。",
        "",
        "## 指标含义",
        "",
        "- **Hit@3**：Top-3 中命中任一标准来源组的题目比例。多文档题只命中一组也算此指标命中。",
        "- **全部来源覆盖@3**：题目要求的每个来源组都被命中；对比题比 Hit@3 更严格。",
        "- **证据锚点覆盖**：被检索父页中包含参考数字/术语，仅表示证据可用，不等于答案正确。",
        "- **答案锚点覆盖**：最终输出实际包含参考数字/术语，能发现截断遗漏；仍不等于人工语义正确性。",
        "- **检索重复占比**：每题 Top-3 中与前项重复的块数 / 返回块数，再对题目取均值。不是生成文本重复率。",
        "- **无证据题回答率**：标注为不可回答的问题却返回 answered 的比例。是拒答回归指标，不是实测幻觉率。",
        "",
        "## E1 分块参数",
        "",
        "其余检索条件固定，只改变分块与重叠。",
        "",
        "| 设置 | Hit@3 | 全部来源覆盖@3 | 检索重复占比 |",
        "| --- | --- | --- | --- |",
    ]
    for row in experiments:
        if row["experiment"] == "E1":
            lines.append(
                f"| {row['label']} | {pct(row['hit_at_3'])} | {pct(row['all_sources_at_3'])} | {pct(row['duplicate_ratio'])} |"
            )
    for group, title in [("E2", "召回策略"), ("E3", "融合方式"), ("E4", "MMR 与去重")]:
        lines += [
            "",
            f"## {group} {title}",
            "",
            "| 设置 | Hit@3 | 全部来源覆盖@3 | 检索重复占比 |",
            "| --- | --- | --- | --- |",
        ]
        for row in experiments:
            if row["experiment"] == group:
                lines.append(
                    f"| {row['label']} | {pct(row['hit_at_3'])} | {pct(row['all_sources_at_3'])} | {pct(row['duplicate_ratio'])} |"
                )
    lines += [
        "",
        "## E5 质量门控",
        "",
        "13 条回归问题包含 8 条无证据题和 5 条有证据题。两组都保留范围拒答、元数据过滤和主体覆盖检查，只切换相关性门控。",
        "",
        "| 设置 | 无证据题回答率 | 有证据题回答率 |",
        "| --- | --- | --- |",
    ]
    for row in experiments:
        if row["experiment"] == "E5":
            lines.append(
                f"| {row['label']} | {pct(row['unsupported_answer_rate'])} | {pct(row['supported_answer_rate'])} |"
            )
    count = sum(row["status"] == "answered" for row in answers)
    lines += [
        "",
        "## 生成层与工程验证",
        "",
        f"30 条问题中，证据摘录模式实际回答 {count}/30；最终答案锚点覆盖率 {pct(results['generation']['answer_anchor_coverage'])}。回答样例及引用保存在 `reports/answers.json`。这两个数量都不是答案正确率。",
        "人工正确性、单位和期间判分尚未进行，`reports/manual_review.csv` 保留空白评分列。引用存在不意味着引用足以回答问题。",
        "自动测试覆盖预过滤、未知主体、跨期不足拒答、模型/语料/文件变更、导入去重、合规范围、引文捏造、API 和跨源请求。测试使用无网络替身，业务评测使用真实 BGE，二者分开。",
        "桌面 1440px 与手机 390px 界面经过交互检查：事实查询、来源展示、未入库公司拒答、荐股拒答及横向溢出检查，结果在 `reports/ui-check.json`。",
        "",
        "## 可以下的结论与限制",
        "",
        "在当前小型自建集上，混合检索优于纯向量的 Top-3 来源命中，MMR+去重减少重叠块；RRF 与加权融合打平，六种分块组合也打平，不编造无实际出现的优势。",
        "这是开发自建/回归数据，题目较直接、语料范围窄、报告之间有高度相似结构；开发期间已查看失败样例并修复，因此不是盲测或泛化能力证明。100% 只适用于这 30 条问题。",
        "没有测量自由生成答案的幻觉率，没有真实在线 LLM 调用结果，也没有金融合规认证。下一步应增加独立公司、未见过的复杂问题和人工核对，再冻结新的独立测试集。",
        "",
        "## 复现",
        "",
        "```powershell",
        ".\\verify.ps1",
        ".\\.venv\\Scripts\\python.exe scripts/render_report.py",
        "```",
        "",
    ]
    (ROOT / "docs/evaluation.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
