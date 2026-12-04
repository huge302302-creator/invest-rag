# InvestRAG 知识库黑盒复测 · 2026-12-04

**验收未通过。** 年报问答有一例连续三次命中正确页却漏答年度总额。搜索摘要会对空分页生成带引用的文字。原有 pytest 套件本次运行 360 项通过，1 条警告。

## 可复现的问题

| 优先级 | 复现与实际表现 | 定位 |
| --- | --- | --- |
| 高 | 问“比亚迪2025年的营业收入是多少？”。正式测试及两次独立重试均返回 `answered`，正文仅列四个季度且表示无法确认全年收入。年报第 11 页年度表列出 **803,964,958,000.00 元**。三次引文都在第 11 页，只截到了季度表。该题 Ragas Answer Accuracy 为 0.25。 | 同页含年度表和季度表。问答选窗遗漏年度行，`core/combined.py` 仍以引文通过词面充分性检查结束。可用年度行、期间表头、最终正文数值三者对齐做回归。 |
| 中 | 搜索“贵州茅台2024年茅台酒产品的毛利率是多少？”，`limit=1, offset=10000`。共 143 条结果，当前页为空。摘要首次进入模型调用并超时回退，同参数复测返回 `ready`、94.06% 和 `[1]`。 | `interfaces/api.py` 的 `search_summary` 接受 offset，查档案时固定传 0，产生了当前页无法对应的引用。 |
| 中 | 问“贵州茅台2024年研发人员有多少人？”。正式运行及两次复测均退回整段原文，用户需要在第 11 页摘录中找“公司研发人员的数量 801”。两次复测的整理轨迹均为 `fallback / ValueError`。 | 证据完整，问题出现在生成或校验环节。返回的错误类型不足以判定具体是哪条校验失败。 |
| 评测 | 小语料拒答集把比亚迪 2025 年营收标成不可答。全档案实机脚本只接受 `llm_extractive`，而当前服务也正常返回 `llm_narrative`。 | 小语料标签应随索引范围使用。全档案验收宜核对正文、期间、数值、单位与引用，单列生成模式。 |

## 黑盒问答与项目门槛

实际请求本机 8765 端口。服务健康信息显示 100 份年报、24,365 页、68,459 个分块，实时联网关闭。13 道单轮题包括 8 道单主体事实题（含显式过滤）、2 道比较题、3 道拒答题。数值参考取自仓库既有财报题和档案标注。各轮独立发问；重复复测单列，未加入分母。13 题为回归样本，未做人群或生产分布抽样。

| 检查 | 适用样本 | 本次 | 项目通过线 |
| --- | ---: | ---: | ---: |
| 搜索和问答 HTTP 均成功 | 13 | 13/13 | 100% |
| 业务状态符合题目标签 | 13 | 13/13 | 100% |
| 正文引用编号与引用列表一致，引用逐字存在于对应公司、报告期、URL 和页码；拒答无引用 | 13 | 13/13 | 100% |
| 答案正文包含全部参考数值 | 10 | 9/10 | 100% |
| 最终引用按公司、报告期覆盖全部参考数值 | 10 | 9/10 | 100% |
| 搜索前三条摘录按公司、报告期覆盖全部参考数值 | 10 | 7/10 | ≥80% |
| 空分页摘要返回 empty | 1 | 0/1 | 100% |
| Ragas Answer Accuracy，答案对参考答案 | 10 | 0.900 | ≥0.90 |
| Ragas Faithfulness，答案对最终引用 | 10 | 0.899 | ≥0.95 |
| Ragas Context Recall，搜索前三条摘录对参考答案 | 10 | 0.900 | ≥0.80 |

指标使用 Ragas 0.4.4 的原生实现和 LangSmith 0.16.6 的本地代码评估器。上述数值门槛由本项目本次设定，各项须全部通过，漏评会使对应门槛失败。LangSmith 在本地回放同批 HTTP 输出，关闭结果上传。Ragas 的 30 个语义分数均实评完成，裁判为项目已有的 deepseek-flash，与生成器同模型，未做独立人工标定。评分移除了固定页脚和形如 [1] 的展示编号，保留了正文和回退原文。搜索的上下文取自 /api/search，问答忠实度的证据取自 /api/ask 的最终引文，服务端未公开的中间候选不计分。数值存在性是词面检查，无法单独验证数值所对应的指标或单位。例如 F06 返回大段原文也得到了完整数值分。

指标定义与实验方法见 [Ragas Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)、[Ragas Context Recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/) 和 [LangSmith RAG 评测](https://docs.langchain.com/langsmith/evaluate-rag-tutorial)。

## 全部留出题的公开搜索结果

对现有 archive-chunking 题集的全部 299 道 holdout 题逐条调用 /api/search，带题目原有的公司和报告期过滤，覆盖 52 份年报。无 HTTP 错误，无结果越出过滤范围。前三条中，**136/299** 命中指定标注页，**132/299** 的可见摘录包含指定页的标注原文，**237/299** 在同份报告任意返回页的摘录里出现参考数值。标注自动从来源生成，其他页也可能给出有效证据；同一个数字也可能属于别的指标。

| 指标 | 题数 | 标注页命中 | 标注原文命中 | 任意页出现参考数值 |
| --- | ---: | ---: | ---: | ---: |
| 营业收入 | 52 | 0 | 0 | 42 |
| 经营现金流 | 51 | 2 | 2 | 36 |
| 基本每股收益 | 43 | 17 | 17 | 40 |
| 总资产 | 51 | 25 | 25 | 25 |
| 归母净利润 | 52 | 42 | 42 | 47 |
| 研发投入 | 50 | 50 | 46 | 47 |

对标准来源页的召回，优先检查年度营业收入行和经营活动现金流量净额行的排序。搜索使用档案全文检索，其表现不可直接外推到问答的混合检索链路。

## 复现

从项目根目录执行，保持应用使用同一档案。采集脚本经过实际问答接口，应用会按正常行为创建测试会话。语义评分使用现有模型端点，重新运行会产生模型调用，结果可能浮动。评测依赖装在独立环境中。

```powershell
uv venv tmp/framework-eval --python .venv/Scripts/python.exe
uv pip install --python tmp/framework-eval/Scripts/python.exe ragas==0.4.4 langsmith==0.16.6 python-dotenv openai
.\.venv\Scripts\python.exe scripts/capture_framework_blackbox.py
.\.venv\Scripts\python.exe scripts/evaluate_archive_search_http.py
.\tmp\framework-eval\Scripts\python.exe scripts/score_framework_blackbox.py
```

最后一条命令会写出逐题分数和门槛结果。退出码 1 表示至少一项未达标。保留本轮结果时，给采集和评分脚本传入新的 --output 路径，评分时同时用 --input 指定新采集文件。

题库在 `data/eval/framework-blackbox.jsonl`。同目录报告文件 `framework-blackbox-http.json` 保存正式问答与分页探针，`framework-blackbox-repeats.json` 保存复测，`framework-blackbox-scores.json` 保存评分，`framework-search-holdout.json` 保存逐题检索结果。

