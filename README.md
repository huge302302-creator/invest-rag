# InvestRAG · 中文财报检索与证据问答

输入「贵州茅台 2024 年的营业收入是多少？」，可以看到回答、支持该回答的年报原文，以及跳转到对应 PDF 页的链接。系统按公司和报告期检索；缺少证据时会说明原因。网页、REST API 和 CLI 共用问答入口。

[在 GitHub Codespaces 中打开](https://codespaces.new/huge302302-creator/invest-rag?quickstart=1) · [架构](docs/architecture.md) · [评测与局限](docs/current-baseline.md) · [设计取舍与面试讲解](docs/interview.md)

![完整年报环境中的证据问答界面](reports/answer-narrative.png)

## 运行演示

**Codespaces**　打开上方链接，从 `main` 创建环境。首次初始化会安装锁定的 Linux CPU 依赖，下载 BGE 中文嵌入模型，并为随仓库提供的 30 个页级摘录建立索引。这些摘录来自贵州茅台 2023、2024 年报和比亚迪 2024 年报。初始化完成后在终端执行：

```bash
uv run --no-sync invest-rag serve
```

从 **Ports** 面板打开 **8765**，进入「证据问答」。演示使用本地摘录，无需 LLM API key。先问「贵州茅台2024年营业收入是多少？」，展开引文核对页码；再问「比亚迪明天股价会涨吗？」查看拒答行为。结束后可在 GitHub 的 Codespaces 页面停止实例。

**本机运行**　安装 uv 后，在仓库根目录执行下列命令，浏览器打开 `http://127.0.0.1:8765`。交互式 API 文档在 `/docs`。

```sh
uv sync --locked --python 3.12
uv run --no-sync invest-rag build
uv run --no-sync invest-rag serve
```

**扩展到完整年报**　全文环境使用公开年报 PDF 的文本层构建 SQLite FTS5 页索引；启用档案向量化后，同一批年报也进入混合问答索引。首次克隆仅包含演示摘录和实验记录，原始 PDF、全文档案和模型需在本机生成或下载。采集与索引设置见[运行手册](docs/runbook.md)和[全文分块实验](reports/chunking-study.md)。

## 实现

- **搜索**按公司和年度过滤，再返回带页码的原文窗口。财报表格需要同时保留表头、单位和目标行，避免把季度数据当作全年数值。
- **问答**使用 BGE + FAISS HNSW 和 BM25 混合召回，通过 RRF 融合、可选精排和 MMR 去重。模型模式会校验引用编号、原文连续子串和数值；未通过时回退到摘录。每条回答都可通过 `trace_id` 追踪。[检索实现](src/invest_rag/retrieval/service.py) · [引用校验](src/invest_rag/guardrails/faithfulness.py)
- **部署**默认使用本地模型和内存会话。按需启用 strict Agent、Redis、MCP 或 OpenVINO。问答工作进程有独立预算和有界队列，过载会返回 HTTP 429。[进程数与吞吐实测](reports/worker-scaling.md)

## 在完整知识库上的实测

本机完整知识库包含 100 份年报、38 家公司、24,365 页和 68,459 个分块。以下结果来自 2026-12-04 对运行中服务发出的新 HTTP 请求。

| 检查 | 结果 | 适用范围 |
| --- | --- | --- |
| 原文检索 | Top‑3 命中标注页及原文均为 293/299（97.99%） | 52 份报告，显式指定公司和年度。6 道未命中，其中 5 道涉及年末资产总额。[逐题结果](reports/retest-20261204132648-holdout.json) |
| LangSmith 本地规则评估 | 13/13 状态和引用检查通过；10/10 道可答题覆盖参考数值 | 10 道可答题、3 道应拒答题。引文与本地档案原页逐字核对。[原始响应](reports/retest-20261204132648-http.json) |
| Ragas 模型评估 | Answer Accuracy 0.975，Faithfulness 1.000，Context Recall 1.000 | 同一组 10 道已知可答题；生成器和裁判均为 DeepSeek Flash。独立人工正确率待评。[框架版本、逐题评分与门槛](reports/retest-20261204132648-scores.json) |
| 补充问答 | 主服务 3/4，修复预览 4/4 | 中兴通讯营收在主服务回退到摘录，答案及引文仍包含参考数值。[主服务](reports/retest-20261204132648-extra.json) · [预览实例](reports/retest-20261204132648-preview-extra.json) |

另有采用独立索引的公开 CFQA 评测，保留上游参考答案和页码。[题集选择与复现](data/benchmarks/cfqa/README.md)

## 开发与版本

```sh
uv sync --locked --extra dev
uv run --no-sync ruff check src scripts tests
uv run --no-sync mypy
uv run --no-sync pytest -q
```

`main` 是演示和开发入口。阶段分支保留原始提交，可按下表回看功能引入时的代码与实验。

| 分支 | 阶段 |
| --- | --- |
| `upgrade/p0-p4`、`feat/s1-baseline` | 工程基线与外部评测 |
| `feat/langgraph`、`feat/web-sources` | 工作流迁移与公告补检 |
| `feat/agent-loop`、`feat/multi-agent` | 反馈环、多工具与预算 |
| `feat/agent-platform` | 全文档案、进程池和黑盒复测 |

[运行与 API 手册](docs/runbook.md) · [评测方法](docs/evaluation.md) · [数据来源与署名](docs/sources-and-attribution.md) · [GitHub Actions](https://github.com/huge302302-creator/invest-rag/actions)
