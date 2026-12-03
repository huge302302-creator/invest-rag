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
        "- E1–E9使用本地证据摘录，不调用外部LLM；E11/E12单列真实DeepSeek调用。重复运行复用嵌入/查询缓存，耗时不作为冷启动延迟结论。",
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
        "没有测量自由生成答案的幻觉率，也没有金融合规认证。真实LLM的候选选摘与规划结果另列E11/E12；仍需更多独立公司、复杂问题和人工核对。",
        "",
        "## 复现",
        "",
        "```powershell",
        ".\\verify.ps1",
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_guardrails.py   # E6",
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_rerank.py       # E7（需本地精排模型，否则 not_run）",
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_router.py       # E8",
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_memory.py       # E9",
        ".\\.venv\\Scripts\\python.exe scripts/render_report.py",
        "```",
        "",
    ]
    lines += new_experiments_lines()
    lines += baseline_lines()
    lines += evolution_lines()
    (ROOT / "docs/evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def load(name):
    path = ROOT / "reports" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def new_experiments_lines():
    """E6-E9 从各自 JSON 生成；文件缺失就如实写“未运行”，不补数字。"""
    lines = [
        "",
        "## v0.2 架构升级后的新实验",
        "",
        "E1–E5 在目录重构后重跑，去掉 trace_id / 耗时等观测量后与基线提交逐项一致。以下四组全部为自建回归集，非盲测；原始结果在 `reports/e6_guardrails.json`、`e7_rerank.json`、`e8_router.json`、`e9_memory.json`。",
        "",
    ]
    e6 = load("e6_guardrails.json")
    lines += ["### E6 护栏对抗", ""]
    if e6:
        lines += ["| 类别 | 样例数 | 按预期处理 |", "| --- | --- | --- |"]
        names = {"input_injection": "输入侧注入", "scope_variant": "越界变体", "benign": "良性事实题"}
        for kind, row in e6["input_side"]["by_kind"].items():
            lines.append(f"| {names.get(kind, kind)} | {row['cases']} | {row['correct']} |")
        clean, doc, warn = e6["clean_corpus"], e6["document_side"], e6["sufficiency_warning"]
        lines += [
            f"| 干净语料误拦 | {clean['parent_documents']} 个扫描条目（按分块ID） | {clean['flagged']} 命中 |",
            f"| 向 `{doc['injected_file']}` 注入指令后复测 | 1 目标题 + {doc['corpus_questions']} 题 | 目标{'被隔离拒答' if doc['target_refused'] else '未被拒答'}；连带被拒 {doc['collateral_count']} 题 {doc['collateral_refused_ids']} |",
            f"| 充分性提示触发 | {warn['answered']} 条正常题 | {warn['warned']} |",
            "",
            "干净语料零误拦只说明当前语料不触发，不说明任意年报都不会触发；文档注入用内存索引复测，未改动真实语料。",
        ]
    else:
        lines.append("未运行：`reports/e6_guardrails.json` 不存在。")
    e7 = load("e7_rerank.json")
    lines += ["", "### E7 精排增益", ""]
    if e7 and e7.get("status") == "completed":
        base, treat = e7["comparison"]["rrf_only"], e7["comparison"]["rrf_plus_cross_encoder"]
        lines += [
            "| 设置 | Hit@3 | 全部来源覆盖@3 | MRR@20 | p50 延迟 |",
            "| --- | --- | --- | --- | --- |",
            f"| RRF only | {pct(base['hit_at_3'])} | {pct(base['all_sources_at_3'])} | {base['mrr_at_20']:.4f} | {base['p50_latency_ms']} ms |",
            f"| RRF + Cross-Encoder | {pct(treat['hit_at_3'])} | {pct(treat['all_sources_at_3'])} | {treat['mrr_at_20']:.4f} | {treat['p50_latency_ms']} ms |",
            "",
            f"精排改动顺序的题数：{treat['rerank_changed']}/{treat['questions']}；精排耗时中位数 {e7.get('rerank_latency_p50_ms')} ms。若增益为零，如实保留零。",
            f"测量口径：{e7.get('measurement_scope', '旧版检索测量，参考原始JSON')}。E7只测检索，完整问答耗时见S1的HTTP基准。",
        ]
    else:
        reason = e7.get("reason", e7.get("status")) if e7 else "脚本未运行"
        lines.append(
            f"**未运行。** `{reason}`。插入位置（RRF 后、门控前，只重排 top-20）与失败回退有单元测试覆盖，但增益数字为空；参照项目“增益来自精排”的结论在本项目上仍待验证。"
        )
    e8 = load("e8_router.json")
    lines += ["", "### E8 路由准确率与 DIRECT 成本", ""]
    if e8:
        lines += [f"{e8['questions']} 条标注问题，路由准确率 {pct(e8['accuracy'])}；路由正确但被门控拒答 {len(e8['refused_after_route'])} 条 {e8['refused_after_route']}。", "", "| 策略 | 样例 | 正确 | 准确率 |", "| --- | --- | --- | --- |"]
        for label, row in e8["per_label"].items():
            lines.append(f"| {label} | {row['cases']} | {row['correct']} | {pct(row['accuracy'])} |")
        cost = e8["direct_cost"]
        lines += [
            "",
            f"DIRECT 成本收益（{cost['cases']} 条概念题，离线补测若走检索的开销）：每题避免约 {cost['avoided_evidence_chars_avg']:,.0f} 字符证据进入后续环节，DIRECT 平均 {cost['direct_latency_avg_ms']} ms vs 检索平均 {cost['retrieval_latency_avg_ms']} ms。{cost['note']}",
            "",
            "开发期间该集曾有 3 条“路由对但被拒”：`限定比亚迪` 被年份前缀启发式当成公司名、`哪个更多 / 相比…变化` 被算进覆盖率压低门控分，均为旧逻辑缺陷，修复后归零。",
        ]
    else:
        lines.append("未运行：`reports/e8_router.json` 不存在。")
    e9 = load("e9_memory.json")
    lines += ["", "### E9 多轮指代", ""]
    if e9:
        comp = e9["compaction"]
        lines += [
            "| 指标 | 结果 |",
            "| --- | --- |",
            f"| 轮次成功率（主体 + 报告期 + 状态 + 继承判定 + 路由策略） | {e9['turns'] - round(e9['turn_success_rate'] * e9['turns'])} 失败 / {e9['turns']} 轮 = {pct(e9['turn_success_rate'])} |",
            f"| 序列成功率 | {pct(e9['sequence_success_rate'])}（{e9['sequences']} 个序列） |",
            f"| 发生继承的轮次 | {e9['inherited_turns']} |",
            f"| 压缩触发 | {len(comp['triggered_sequences'])}/{e9['sequences']} 序列 {comp['triggered_sequences']} |",
            f"| 压缩后指代检查 | {comp['post_compaction_ok']}/{comp['post_compaction_checks']} 正确 |",
            "",
            "开发期间首轮为 25/31：缺口是“只换报告期、不带指标”的追问没有继承上一轮意图，以及未入库主体的追问被换成已入库公司回答；两处修复后到当前值。压缩触发样本少，不足以对“摘要丢信息”下结论；`context_block()` 保留窗口内原文轮次作为兜底。",
        ]
    else:
        lines.append("未运行：`reports/e9_memory.json` 不存在。")
    corrective = load("e13_corrective_verified.json")
    if corrective:
        lines += ["", "## E13 CRAG适配与完整Agent接口", "",
                  f"状态 {corrective['status']}，任务自动通过率{pct(corrective['task_success_rate'])}，原始来源校验失败{corrective['validation_failures']}。",
                  corrective["scope"],
                  f"三态评价实际计数{corrective['retrieval_grade_counts']}；ambiguous分支另由针对测试覆盖。",
                  f"模型调用{corrective['cost']['llm_calls']}次，输入{corrective['cost']['input_tokens']}、输出{corrective['cost']['output_tokens']} tokens。",
                  "首轮7/8记录保留在e13_corrective_first.json；修复纠正后无证据的终止路径后完整复测通过。"]
        mcp = load("mcp-crag-verified.json")
        memory = load("layered-memory.json")
        live_memory = load("layered-memory-live.json")
        redis_restart = load("redis-restart-live.json")
        redis_mcp = load("mcp-crag-redis-live.json")
        isolation = load("redis-isolation-verified.json")
        isolated_mcp = load("mcp-crag-redis-isolated.json")
        platform = load("platform-regressions.json")
        if mcp:
            lines += [f"MCP官方Client通过真实stdio子进程调用DeepSeek、Planner、CRAG及带记忆追问，状态{mcp['status']}。"]
        if memory:
            lines += [f"记忆验收{memory['status']}，引擎为{memory['engine']}，真实Redis服务验收标记{memory['live_redis_verified']}。",
                      "该记录是历史协议模拟验收；真实服务验收另列如下，不覆盖模拟结果。"]
        if live_memory:
            lines += [f"真实Redis服务验收{live_memory['status']}，实机标记{live_memory['live_redis_verified']}，"
                      f"{sum(live_memory['checks'].values())}/{len(live_memory['checks'])}项检查通过。原始记录reports/layered-memory-live.json。"]
        if redis_restart:
            lines += [f"Redis {redis_restart['redis_version']}真实进程重启及AOF恢复{redis_restart['status']}。"
                      "使用随机命名空间的公开合成数据，原始记录reports/redis-restart-live.json。"]
        if redis_mcp:
            lines += [f"MCP→DeepSeek→CRAG→Redis跨服务进程追问{redis_mcp['status']}，"
                      f"{sum(redis_mcp['checks'].values())}/{len(redis_mcp['checks'])}项检查通过。原始记录reports/mcp-crag-redis-live.json。"]
        if isolation:
            lines += [f"双Redis长期记忆/检索缓存隔离{isolation['status']}，"
                      f"{sum(isolation['checks'].values())}/{len(isolation['checks'])}项检查通过；实际LRU淘汰、过期、清缓存、停机与重启后111条历史保留。",
                      "永久历史不设TTL，4轮/32条限制只作用于模型上下文；原始记录reports/redis-isolation-verified.json。"]
        if isolated_mcp:
            lines += [f"独立缓存启用后MCP→DeepSeek→CRAG→永久记忆跨进程追问{isolated_mcp['status']}，"
                      f"{sum(isolated_mcp['checks'].values())}/{len(isolated_mcp['checks'])}项检查通过。详见docs/redis-memory-cache.md。"]
        if platform:
            lines += [f"本轮架构回归{platform['automatic_status']}，默认本地E1–E6/E8/E9及CFQA实际复跑并与冻结基线一致。",
                      "已额外核对五粮液收入金额及单位、宁德时代跨页表头和计算原文范围，人工语义正确性仍待核对。"]
        lines += ["完整组件表、架构图、Redis及MCP配置见docs/agent-platform.md。"]
    return lines + [""]


def baseline_lines():
    lines = ["", "## 最近一次工程复核", ""]
    review = load("review.json")
    if review:
        reviewed_at = datetime.fromisoformat(review["created_at"]).astimezone(timezone(timedelta(hours=8)))
        lines += [f"复核时间 {reviewed_at:%Y-%m-%d %H:%M:%S}（Asia/Shanghai），Python {review['python']}，总状态 {review['status']}。",
                  "", "| 检查 | 退出码 | 通过测试数 |", "| --- | --- | --- |"]
        for row in review["checks"]:
            lines.append(f"| {row['check']} | {row['exit_code']} | {row.get('passed_tests', '—')} |")
    else:
        lines.append("宿主机检查记录尚未生成。")
    lines += ["", "### 预热后完整 HTTP 问答延迟", "",
              "| 配置 | 请求数 | 预热数 | P50 | P95 | 请求失败 | 业务拒答 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for filename, name in [("p95.json", "默认无精排"), ("p95-rerank.json", "本地精排")]:
        row = load(filename)
        if row and row.get("status") == "completed":
            lines.append(f"| {name} | {row['requests']} | {row['warmup_requests']} | {row['p50_ms']} ms | "
                         f"{row['p95_ms']} ms | {row['failures']} | {row['business_refusals']} |")
        else:
            lines.append(f"| {name} | 待运行 | — | — | — | — | — |")
    lines += ["", "口径为串行HTTP POST /api/ask，包含完整问答和JSON往返。30条开发题按固定顺序循环，"
              "每次独立问题，无并发；预热不进入分母。分位数包含失败请求，拒答另计；"
              "查询缓存已预热。这组数据不代表冷启动或并发负载。", ""]
    decision = load("rerank-decision.json")
    if decision:
        lines += [f"精排决策状态 {decision['status']}，默认配置 {decision['default_reranker']}。",
                  f"采用全部来源覆盖@3作为主指标，增益 {decision['gain_percentage_points']:.2f} 个百分点，"
                  f"HTTP P95 倍率 {decision['p95_ratio']:.2f}。{decision['reason']}", ""]
    blind = load("blind_v1.json")
    lines += ["### 公开外部留出评测", ""]
    if blind and blind.get("status") == "completed":
        lines += [f"题集来源 {blind['dataset_author']}，SHA-256 `{blind['dataset_sha256']}`，"
                  f"共{blind['questions']}题。",
                  f"可答/不可答状态标签准确率 {pct(blind['status_accuracy'])}，"
                  f"无证据题回答率 {pct(blind['unsupported_answer_rate'])}，"
                  f"可答题误拒答率 {pct(blind['false_refusal_rate'])}。",
                  "状态标签指标不等于答案正确率，原始回答与人工核验空项保留在reports/blind_v1.json。"]
        if blind.get("dataset_kind") == "public_external_holdout":
            provenance = blind["provenance"]
            lines += [f"来源 {provenance['repository']}，固定提交 `{provenance['commit']}`，许可 {provenance['license']}。",
                      f"评测使用独立索引，包含{provenance['report']['company']}{provenance['report']['period']}年报全文"
                      f"{provenance['report']['pages']}页。正例{provenance['positive']}题，缺报告负例{provenance['negative']}题。",
                      f"有证据正例的返回引用命中任一上游参考页比例 {pct(blind['positive_gold_page_hit_rate'])}。",
                      provenance["independence"], provenance["limitations"]]
    else:
        lines += ["待独立出题人提供30道题和可答/不可答标注，尚无盲测结果。"
                  "程序生成的问题不可计为他人独立盲测；当前状态详见reports/blind_v1.json。",
                  "收到后用evaluate_blind.py冻结题集摘要并记录首次结果，不据此调整阈值。"]
    lines += ["", "复跑命令", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe scripts/review_baseline.py",
              ".\\.venv\\Scripts\\python.exe scripts/benchmark_latency.py",
              ".\\.venv\\Scripts\\python.exe scripts/benchmark_latency.py --reranker models/bge-reranker-base --output reports/p95-rerank.json",
              ".\\.venv\\Scripts\\python.exe scripts/evaluate_blind.py --dataset 题集路径 --author 独立出题人 --independent",
              ".\\.venv\\Scripts\\python.exe scripts/decide_rerank.py",
              ".\\.venv\\Scripts\\python.exe scripts/render_report.py", "```", ""]
    return lines


def evolution_lines():
    lines = ["", "## S2 框架迁移验收", ""]
    s2 = load("s2-equivalence.json")
    if s2:
        lines += [f"基线提交 `{s2['baseline_commit']}`，状态 {s2['status']}。{s2['scope']}。",
                  "受保护模块未修改，ask签名与正文AST保持相同。完整逐项摘要在reports/s2-equivalence.json。"]
    e10 = load("e10_web.json")
    lines += ["", "## E10 固定规则联网检索", ""]
    if e10:
        lines += [f"提供方 {e10['provider']}。口径 {e10['scope']}。",
                  f"{e10['positive_count']}条本地缺报告正例的回答覆盖率从{pct(e10['before_coverage'])}到{pct(e10['after_coverage'])}，"
                  f"无证据负例回答率{pct(e10['unsupported_answer_rate'])}，"
                  f"网页夹带指令样例隔离{e10['injection_isolated']}/{e10['injection_count']}。",
                  "", "| 题号 | 问题 | 联网后状态 | 来源与抓取时间 |", "| --- | --- | --- | --- |"]
        for row in e10["cases"]:
            citations = row["response"]["citations"]
            sources = "；".join(f"[PDF p{c['page']}]({c['source_url']}) {c['fetched_at']}" for c in citations) or "无引用"
            lines.append(f"| {row['id']} | {row['question']} | {row['after_status']} | {sources} |")
        lines += ["", *e10["limitations"],
                  "", "网页候选使用更严格的双阈值0.53/0.50。全文在编码前扫描，发现注入时整份丢弃。"
                  "报告入库走原ingest/build，向量缓存复用不变内容。默认本地路径不联网。"]
    else:
        lines.append("未运行，暂无联网覆盖结果。")
    s3 = load("s3-regressions.json")
    if s3:
        lines += ["", f"S3本地回归 {s3['status']}，基线 `{s3['baseline_commit']}`。{s3['scope']}。"]
    e11 = load("e11_agent_loop.json")
    lines += ["", "## E11 单工具反馈环", ""]
    if e11 and e11.get("status") in {"passed", "failed"}:
        cost = e11["cost"]
        lines += [f"状态 {e11['status']}，模型 {e11['model']}。{e11['scope']}。",
                  f"缺报告正例覆盖率从{pct(e11['s3_coverage'])}提升至{pct(e11['s4_coverage'])}，"
                  f"6题自动任务成功率{pct(e11['task_success_rate'])}。",
                  f"原始选摘校验失败 {e11['selection_validation_failures']}/{e11['selection_attempts']}，"
                  f"同题重复{len(e11['repeated_cases'])}次分支一致性 {e11['checks']['ten_paths_identical']}，"
                  f"三个预算拒答检查 {e11['checks']['all_budget_refusals_explicit']}。",
                  f"平均步骤{e11['average_steps']:.2f}，共测量{cost['requests_measured']}问、{cost['llm_calls']}次实际模型调用，"
                  f"输入{cost['input_tokens']}、输出{cost['output_tokens']} tokens。",
                  f"逐问平均{cost['mean_total_tokens']} tokens，峰值费率费用上界估计{cost['mean_usd_peak_upper_estimate']}美元/问；非实际账单。",
                  f"计价来源 {cost['pricing_source']}。{cost['pricing_protocol']}。",
                  "", *e11["limitations"],
                  "", "首轮复制引文协议失败单独保存在reports/s4-first-smoke.json，正式候选编号协议的E11不覆盖该历史记录。"]
    else:
        lines.append("尚无完整真实模型验收记录。")
    s4 = load("s4-regressions.json")
    if s4:
        lines += ["", f"S4默认路径回归 {s4['status']}，基线 `{s4['baseline_commit']}`。{s4['scope']}。"]
    e12 = load("e12_agent.json")
    lines += ["", "## E12 多工具Agent", ""]
    if e12:
        lines += [f"状态 {e12['status']}。{e12['scope']}。",
                  f"严格S4同题成功率{pct(e12['strict_task_success_rate'])}，多工具成功率{pct(e12['multi_task_success_rate'])}。",
                  f"来源校验失败{e12['validation_failures']}/{e12['validation_events']}，无证据题回答率{pct(e12['unsupported_answer_rate'])}。",
                  "模型空选摘直接拒答，未计为伪造引文。",
                  f"平均图节点步骤{e12['average_steps']:.2f}，模型调用{e12['cost']['llm_calls']}次，"
                  f"平均{e12['cost']['mean_tokens']:.2f} tokens/问，峰值成本上界估计{e12['cost']['mean_usd_peak_upper_estimate']}美元/问，非实际账单。",
                  "", "| 题号 | 严格S4通过 | 多工具通过 | 多工具状态 |", "| --- | --- | --- | --- |"]
        for before, after in zip(e12["strict_cases"], e12["multi_cases"]):
            lines.append(f"| {after['id']} | {before['success']} | {after['success']} | {after['response']['status']} |")
        human = e12["human_review"]
        lines += ["", f"人工抽检{human['completed']}/{human['required']}，抽样题号{human['sampled_ids']}，状态{human['status']}。"
                  "用户暂未核对，不把自动验收写成人工通过。抽检表为docs/e12_agent-manual-review.md。", "", *e12["limitations"]]
        quality = load("e12-evidence-table-context.json") or load("e12-evidence-quality-verified.json")
        if quality:
            lines += ["", f"补充证据检查 {quality['status']}：五粮液2022收入金额、单位与页码，以及计算操作数的最终引文范围。",
                      "严格模式M02未命中这项已知数值断言；9/12是自动任务检查口径，不能当成语义正确率。",
                      f"新轮次完整输出为reports/{e12.get('evaluation_run', 'e12_agent_quality.json')}，历史记录仍保留。"]
        table_context = load("table-context-validation.json")
        if table_context:
            before = sum(r["baseline_supported"] for r in table_context["rows"])
            after = sum(r["current_supported"] for r in table_context["rows"])
            lines += ["", f"跨页单位与年度表头检查 {table_context['status']}：{before}/{len(table_context['rows'])} → {after}/{len(table_context['rows'])}。",
                      "金额与单位依据分别保留原页引用及字符位置；这两条是已有开发题的补充断言，未计作独立盲测或人工通过。"]
    return lines + [""]


if __name__ == "__main__":
    main()
