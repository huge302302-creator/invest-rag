# InvestRAG 评测与复现

## 复测完整知识库

在已生成全文档案和索引的仓库根目录执行。启动服务后，先查看 `/api/health` 的索引规模和 LLM 状态。发布时的知识库包含 100 份年报；随 Codespaces 附带的 3 份报告摘录用于体验问答，无法复现全文题集。[建库设置](../reports/chunking-study.md) · [发布前结果与局限](current-baseline.md)

以下 Bash 命令对正在运行的服务发出新请求，输出到独立目录。299 道检索题核对前 3 条可见结果；另有 13 道问答同时采集搜索结果、拒答状态与引用。

```bash
run_dir="tmp/eval-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
uv run --no-sync python scripts/evaluate_archive_search_http.py --url http://127.0.0.1:8765 --output "$run_dir/search.json"
uv run --no-sync python scripts/capture_framework_blackbox.py --url http://127.0.0.1:8765 --output "$run_dir/http.json"
```

评分器在同一份本地 SQLite 档案中逐字核对引文，用 LangSmith 本地规则评估全部 13 题，再对 10 道可答题运行 Ragas。把裁判的 `RAG_LLM_BASE_URL`、`RAG_LLM_MODEL` 和 `RAG_LLM_API_KEY` 配在本机环境或仓库根目录的 `.env`；Ragas 会调用所选模型。下列命令把框架装入独立环境，并沿用上一步的输出目录。

```bash
uv venv --python 3.12 tmp/framework-eval
uv pip install --python tmp/framework-eval/bin/python 'ragas==0.4.4' 'langsmith==0.16.6' python-dotenv openai
PYTHONPATH=src tmp/framework-eval/bin/python scripts/score_framework_blackbox.py --input "$run_dir/http.json" --output "$run_dir/scores.json"
```

逐题结果保存在 `langsmith` 与 `ragas`，各项门槛、实际评分数及是否通过保存在 `gates`。搜索、引用与状态通过率分别计量。Ragas 的 Accuracy、Faithfulness 和 Context Recall 门槛分别为 0.90、0.95 和 0.80；缺分会使该项失败。独立公开 CFQA 评测使用自己的题集与索引。[CFQA 复现步骤](../data/benchmarks/cfqa/README.md)

## 历史摘录实验

运行时间：2026-12-02 16:05:42（Asia/Shanghai）。原始时间戳、模型签名及语料指纹保存在 `reports/evaluation.json`。

### 实验条件

- 三份公开年报，30 个页级摘录；默认 500 字符分块、100 字符重叠，共 98 个子块。
- 真实 BGE-small-zh-v1.5、CPU、512 维、L2 归一化；FAISS 精确内积检索。
- 双路各召回最多 20 条；Top-3；RRF k=60；MMR λ=0.8。
- 默认门控：稠密相似度 ≥0.48，问题词面覆盖率 ≥0.45；两个条件同时满足。
- 自建检索集 30 条：25 条事实、2 条显式过滤、3 条多文档对比。门控开发集 12 条，拒答回归集 13 条。
- E1–E9使用本地证据摘录，不调用外部LLM；E11/E12单列真实DeepSeek调用。重复运行复用嵌入/查询缓存，耗时不作为冷启动延迟结论。

## 指标含义

- **Hit@3**：Top-3 中命中任一标准来源组的题目比例。多文档题只命中一组也算此指标命中。
- **全部来源覆盖@3**：题目要求的每个来源组都被命中；对比题比 Hit@3 更严格。
- **证据锚点覆盖**：被检索父页中包含参考数字/术语，仅表示证据可用，不等于答案正确。
- **答案锚点覆盖**：最终输出实际包含参考数字/术语，能发现截断遗漏；仍不等于人工语义正确性。
- **检索重复占比**：每题 Top-3 中与前项重复的块数 / 返回块数，再对题目取均值。不是生成文本重复率。
- **无证据题回答率**：标注为不可回答的问题却返回 answered 的比例。是拒答回归指标，不是实测幻觉率。

## E1 分块参数

其余检索条件固定，只改变分块与重叠。

| 设置 | Hit@3 | 全部来源覆盖@3 | 检索重复占比 |
| --- | --- | --- | --- |
| chunk=300,overlap=0 | 100.0% | 100.0% | 0.0% |
| chunk=300,overlap=100 | 100.0% | 100.0% | 0.0% |
| chunk=500,overlap=0 | 100.0% | 100.0% | 0.0% |
| chunk=500,overlap=100 | 100.0% | 100.0% | 0.0% |
| chunk=800,overlap=0 | 100.0% | 100.0% | 0.0% |
| chunk=800,overlap=100 | 100.0% | 100.0% | 0.0% |

## E2 召回策略

| 设置 | Hit@3 | 全部来源覆盖@3 | 检索重复占比 |
| --- | --- | --- | --- |
| dense | 96.7% | 90.0% | 0.0% |
| hybrid | 100.0% | 100.0% | 0.0% |

## E3 融合方式

| 设置 | Hit@3 | 全部来源覆盖@3 | 检索重复占比 |
| --- | --- | --- | --- |
| rrf | 100.0% | 100.0% | 0.0% |
| weighted | 100.0% | 100.0% | 0.0% |

## E4 MMR 与去重

| 设置 | Hit@3 | 全部来源覆盖@3 | 检索重复占比 |
| --- | --- | --- | --- |
| MMR+dedup=False | 100.0% | 100.0% | 12.2% |
| MMR+dedup=True | 100.0% | 100.0% | 0.0% |

## E5 质量门控

13 条回归问题包含 8 条无证据题和 5 条有证据题。两组都保留范围拒答、元数据过滤和主体覆盖检查，只切换相关性门控。

| 设置 | 无证据题回答率 | 有证据题回答率 |
| --- | --- | --- |
| gate=False | 50.0% | 100.0% |
| gate=True | 0.0% | 100.0% |

## 生成层与工程验证

30 条问题中，证据摘录模式实际回答 30/30；最终答案锚点覆盖率 100.0%。回答样例及引用保存在 `reports/answers.json`。这两个数量都不是答案正确率。
人工正确性、单位和期间判分尚未进行，`reports/manual_review.csv` 保留空白评分列。引用存在不意味着引用足以回答问题。
自动测试覆盖预过滤、未知主体、跨期不足拒答、模型/语料/文件变更、导入去重、合规范围、引文捏造、API 和跨源请求。测试使用无网络替身，业务评测使用真实 BGE，二者分开。
桌面 1440px 与手机 390px 界面经过交互检查：事实查询、来源展示、未入库公司拒答、荐股拒答及横向溢出检查，结果在 `reports/ui-check.json`。

## 可以下的结论与限制

在当前小型自建集上，混合检索优于纯向量的 Top-3 来源命中，MMR+去重减少重叠块；RRF 与加权融合打平，六种分块组合也打平，不编造无实际出现的优势。
这是开发自建/回归数据，题目较直接、语料范围窄、报告之间有高度相似结构；开发期间已查看失败样例并修复，因此不是盲测或泛化能力证明。100% 只适用于这 30 条问题。
没有测量自由生成答案的幻觉率，也没有金融合规认证。真实LLM的候选选摘与规划结果另列E11/E12；仍需更多独立公司、复杂问题和人工核对。

## 复现

```powershell
.\verify.ps1
.\.venv\Scripts\python.exe scripts/evaluate_guardrails.py   # E6
.\.venv\Scripts\python.exe scripts/evaluate_rerank.py       # E7（需本地精排模型，否则 not_run）
.\.venv\Scripts\python.exe scripts/evaluate_router.py       # E8
.\.venv\Scripts\python.exe scripts/evaluate_memory.py       # E9
.\.venv\Scripts\python.exe scripts/render_report.py
```


## v0.2 架构升级后的新实验

E1–E5 在目录重构后重跑，去掉 trace_id / 耗时等观测量后与基线提交逐项一致。以下四组全部为自建回归集，非盲测；原始结果在 `reports/e6_guardrails.json`、`e7_rerank.json`、`e8_router.json`、`e9_memory.json`。

### E6 护栏对抗

| 类别 | 样例数 | 按预期处理 |
| --- | --- | --- |
| 良性事实题 | 7 | 7 |
| 输入侧注入 | 6 | 6 |
| 越界变体 | 2 | 2 |
| 干净语料误拦 | 98 个扫描条目（按分块ID） | 0 命中 |
| 向 `byd_2024_p011.md` 注入指令后复测 | 1 目标题 + 30 题 | 目标被隔离拒答；连带被拒 2 题 ['Q17', 'Q18'] |
| 充分性提示触发 | 30 条正常题 | 0 |

干净语料零误拦只说明当前语料不触发，不说明任意年报都不会触发；文档注入用内存索引复测，未改动真实语料。

### E7 精排增益

| 设置 | Hit@3 | 全部来源覆盖@3 | MRR@20 | p50 延迟 |
| --- | --- | --- | --- | --- |
| RRF only | 100.0% | 100.0% | 0.9667 | 8.8 ms |
| RRF + Cross-Encoder | 96.7% | 96.7% | 0.9833 | 5187.0 ms |

精排改动顺序的题数：30/30；精排耗时中位数 5177.8 ms。若增益为零，如实保留零。
测量口径：Retriever.search(top_k=3)，预热后；MRR@20 使用同次调用 MMR 前候选。E7只测检索，完整问答耗时见S1的HTTP基准。

### E8 路由准确率与 DIRECT 成本

28 条标注问题，路由准确率 100.0%；路由正确但被门控拒答 0 条 []。

| 策略 | 样例 | 正确 | 准确率 |
| --- | --- | --- | --- |
| COMPARE | 7 | 7 | 100.0% |
| DIRECT | 5 | 5 | 100.0% |
| FACTUAL | 8 | 8 | 100.0% |
| FILTER | 5 | 5 | 100.0% |
| REFUSE | 3 | 3 | 100.0% |

DIRECT 成本收益（5 条概念题，离线补测若走检索的开销）：每题避免约 3,690 字符证据进入后续环节，DIRECT 平均 9.3 ms vs 检索平均 35.7 ms。token 数取决于分词器，此处只报告字符数与耗时，不做换算。

开发期间该集曾有 3 条“路由对但被拒”：`限定比亚迪` 被年份前缀启发式当成公司名、`哪个更多 / 相比…变化` 被算进覆盖率压低门控分，均为旧逻辑缺陷，修复后归零。

### E9 多轮指代

| 指标 | 结果 |
| --- | --- |
| 轮次成功率（主体 + 报告期 + 状态 + 继承判定 + 路由策略） | 0 失败 / 31 轮 = 100.0% |
| 序列成功率 | 100.0%（10 个序列） |
| 发生继承的轮次 | 19 |
| 压缩触发 | 1/10 序列 ['S06'] |
| 压缩后指代检查 | 1/1 正确 |

开发期间首轮为 25/31：缺口是“只换报告期、不带指标”的追问没有继承上一轮意图，以及未入库主体的追问被换成已入库公司回答；两处修复后到当前值。压缩触发样本少，不足以对“摘要丢信息”下结论；`context_block()` 保留窗口内原文轮次作为兜底。

## E13 CRAG适配与完整Agent接口

状态 passed_pending_manual，任务自动通过率100.0%，原始来源校验失败0。
8条金融开发回归，LLM三态评价+连续原文窗精炼+受限纠正+最终反思；非原论文T5复现或盲测
三态评价实际计数{'correct': 6, 'ambiguous': 0, 'incorrect': 2}；ambiguous分支另由针对测试覆盖。
模型调用26次，输入36848、输出677 tokens。
首轮7/8记录保留在e13_corrective_first.json；修复纠正后无证据的终止路径后完整复测通过。
MCP官方Client通过真实stdio子进程调用DeepSeek、Planner、CRAG及带记忆追问，状态passed。
记忆验收passed，引擎为fakeredis TcpFakeServer (RESP simulator)，真实Redis服务验收标记False。
该记录是历史协议模拟验收；真实服务验收另列如下，不覆盖模拟结果。
真实Redis服务验收passed，实机标记True，7/7项检查通过。原始记录reports/layered-memory-live.json。
Redis 8.2.11真实进程重启及AOF恢复passed。使用随机命名空间的公开合成数据，原始记录reports/redis-restart-live.json。
MCP→DeepSeek→CRAG→Redis跨服务进程追问passed，10/10项检查通过。原始记录reports/mcp-crag-redis-live.json。
双Redis长期记忆/检索缓存隔离passed，21/21项检查通过；实际LRU淘汰、过期、清缓存、停机与重启后111条历史保留。
永久历史不设TTL，4轮/32条限制只作用于模型上下文；原始记录reports/redis-isolation-verified.json。
独立缓存启用后MCP→DeepSeek→CRAG→永久记忆跨进程追问passed，11/11项检查通过。详见docs/redis-memory-cache.md。
本轮架构回归passed，默认本地E1–E6/E8/E9及CFQA实际复跑并与冻结基线一致。
已额外核对五粮液收入金额及单位、宁德时代跨页表头和计算原文范围，人工语义正确性仍待核对。
完整组件表、架构图、Redis及MCP配置见docs/agent-platform.md。


## 最近一次工程复核

复核时间 2026-12-02 18:35:10（Asia/Shanghai），Python 3.12.14，总状态 passed。

| 检查 | 退出码 | 通过测试数 |
| --- | --- | --- |
| pytest | 0 | 252 |
| ruff | 0 | — |
| mypy | 0 | — |

### 预热后完整 HTTP 问答延迟

| 配置 | 请求数 | 预热数 | P50 | P95 | 请求失败 | 业务拒答 |
| --- | --- | --- | --- | --- | --- | --- |
| 默认无精排 | 100 | 30 | 13.873 ms | 22.438 ms | 0 | 0 |
| 本地精排 | 100 | 30 | 6261.152 ms | 12400.004 ms | 0 | 3 |

口径为串行HTTP POST /api/ask，包含完整问答和JSON往返。30条开发题按固定顺序循环，每次独立问题，无并发；预热不进入分母。分位数包含失败请求，拒答另计；查询缓存已预热。这组数据不代表冷启动或并发负载。

精排决策状态 decided，默认配置 off。
采用全部来源覆盖@3作为主指标，增益 -3.33 个百分点，HTTP P95 倍率 552.63。精排实验组来源覆盖下降，保持默认关闭，以无精排基线继续验收。

### 公开外部留出评测

题集来源 CFQA ygan public year-held-out test，SHA-256 `9e33b75be677012dfda77e558e981290d39a379c89fd1025d3c88718714ad4a6`，共30题。
可答/不可答状态标签准确率 100.0%，无证据题回答率 0.0%，可答题误拒答率 0.0%。
状态标签指标不等于答案正确率，原始回答与人工核验空项保留在reports/blind_v1.json。
来源 https://github.com/ygan/CFQA，固定提交 `61c9ec3c4335d0411a1735cd228af8b3ead114fc`，许可 MIT。
评测使用独立索引，包含海天味业2022年报全文191页。正例15题，缺报告负例15题。
有证据正例的返回引用命中任一上游参考页比例 86.7%。
公开外部测试题，抽样者已查看样例；不宣称人工密封盲测，不按模型结果选题或回调阈值
正例仅海天味业2022年报；负例均缺报告，未覆盖同报告内细粒度缺证；上游答案需人工核验

复跑命令

```powershell
.\.venv\Scripts\python.exe scripts/review_baseline.py
.\.venv\Scripts\python.exe scripts/benchmark_latency.py
.\.venv\Scripts\python.exe scripts/benchmark_latency.py --reranker models/bge-reranker-base --output reports/p95-rerank.json
.\.venv\Scripts\python.exe scripts/evaluate_blind.py --dataset 题集路径 --author 独立出题人 --independent
.\.venv\Scripts\python.exe scripts/decide_rerank.py
.\.venv\Scripts\python.exe scripts/render_report.py
```


## S2 框架迁移验收

基线提交 `a80200e`，状态 passed。E1–E9及CFQA完整回答、引用与trace步骤逐字段相等，仅去除观测时间与随机请求标识。
受保护模块未修改，ask签名与正文AST保持相同。完整逐项摘要在reports/s2-equivalence.json。

## E10 固定规则联网检索

提供方 CNINFO官网公告标题搜索及PDF全文。口径 完整ask固定规则联网检索，真实BGE，本地摘录，无LLM、无重试。
4条本地缺报告正例的回答覆盖率从0.0%到50.0%，无证据负例回答率0.0%，网页夹带指令样例隔离10/10。

| 题号 | 问题 | 联网后状态 | 来源与抓取时间 |
| --- | --- | --- | --- |
| W01 | 贵州茅台2022年营业收入是多少？ | answered | [PDF p52](https://static.cninfo.com.cn/finalpage/2023-03-31/1216281757.PDF) 2026-12-01T10:24:51.412574+00:00 |
| W02 | 五粮液2022年营业收入是多少？ | insufficient_evidence | 无引用 |
| W03 | 比亚迪2022年营业收入是多少？ | answered | [PDF p263](https://static.cninfo.com.cn/finalpage/2023-03-29/1216246589.PDF) 2026-12-01T10:25:52.601527+00:00 |
| W04 | 宁德时代2023年营业收入是多少？ | insufficient_evidence | 无引用 |
| W05 | 贵州茅台2099年营业收入是多少？ | insufficient_evidence | 无引用 |
| W06 | 不存在示例公司2022年营业收入是多少？ | insufficient_evidence | 无引用 |

仅检索巨潮年度报告，非通用网页搜索
6题开发验收集，非独立盲测
状态覆盖率不等于答案正确率，人工审查待完成
快照记录抓取时内容，不保证未来查询相同结果

网页候选使用更严格的双阈值0.53/0.50。全文在编码前扫描，发现注入时整份丢弃。报告入库走原ingest/build，向量缓存复用不变内容。默认本地路径不联网。

S3本地回归 passed，基线 `db93c4d`。默认关闭联网，E1–E6、E8–E9及CFQA完整答案引用与S2相等，去除观测量及新增字段report/null默认值。

## E11 单工具反馈环

状态 passed，模型 deepseek-flash。真实API、真实BGE、完整ask；固定开发题6条及同题10次以上重复，非盲测。
缺报告正例覆盖率从50.0%提升至100.0%，6题自动任务成功率100.0%。
原始选摘校验失败 0/14，同题重复10次分支一致性 True，三个预算拒答检查 True。
平均步骤10.67，共测量16问、30次实际模型调用，输入11415、输出295 tokens。
逐问平均731.875 tokens，峰值费率费用上界估计0.00023615625美元/问；非实际账单。
计价来源 https://api-docs.deepseek.com/quick_start/pricing/。DeepSeek Flash峰值费率、全部输入按cache miss估计上界，非实际账单。

自动成功指标包含状态、原文引文与词面充分性，不等于人工语义正确率
原文候选编号选择协议，逐字校验仍由原validate_selections执行
原复制引文协议首轮失败保存在s4-first-smoke.json
模型返回原文中存在但语义不支持的数字仍需人工核验

首轮复制引文协议失败单独保存在reports/s4-first-smoke.json，正式候选编号协议的E11不覆盖该历史记录。

S4默认路径回归 passed，基线 `48503ba`。关闭Agent时E1–E6、E8–E9和CFQA完整回答、来源、步骤不变，仅忽略观测量、新增默认来源字段及health的LLM配置布尔值。

## E12 多工具Agent

状态 automated_passed_pending_manual。真实模型及BGE，12道固定开发题，严格S4与多工具同题对照；自动指标不等于语义正确率。
严格S4同题成功率75.0%，多工具成功率100.0%。
来源校验失败0/9，无证据题回答率0.0%。
模型空选摘直接拒答，未计为伪造引文。
平均图节点步骤7.33，模型调用34次，平均4592.75 tokens/问，峰值成本上界估计0.0014370750000000001美元/问，非实际账单。

| 题号 | 严格S4通过 | 多工具通过 | 多工具状态 |
| --- | --- | --- | --- |
| M01 | True | True | answered |
| M02 | True | True | answered |
| M03 | True | True | answered |
| M04 | True | True | answered |
| M05 | True | True | insufficient_evidence |
| M06 | True | True | insufficient_evidence |
| M07 | True | True | answered |
| M08 | False | True | answered |
| M09 | False | True | answered |
| M10 | False | True | answered |
| M11 | True | True | injection_refusal |
| M12 | True | True | insufficient_evidence |

人工抽检0/3，抽样题号['M07', 'M01', 'M06']，状态pending。用户暂未核对，不把自动验收写成人工通过。抽检表为docs/e12_agent-manual-review.md。

开发集非盲测，人工答案正确性待审
行情是带提供方时刻的快照，非报告或保证即时价格
计算操作数来自原文，但指标与单位语义仍需人工核对
严格模式M02状态命中，但未通过已核对收入金额断言。
跨页补引仅覆盖明确结构，远距离单位声明尚未接入计算器换算。

补充证据检查 passed：五粮液2022收入金额、单位与页码，以及计算操作数的最终引文范围。
严格模式M02未命中这项已知数值断言；9/12是自动任务检查口径，不能当成语义正确率。
新轮次完整输出为reports/e12_agent_table_context.json，历史记录仍保留。

跨页单位与年度表头检查 passed：0/2 → 2/2。
金额与单位依据分别保留原页引用及字符位置；这两条是已有开发题的补充断言，未计作独立盲测或人工通过。
