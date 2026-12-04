# 当前工程基线与验收口径

## 发布前黑盒复测

在同一全文库上从主服务重新采集 13 道冻结题的搜索与问答响应。LangSmith 在本机核验状态、引用和数值；Ragas 对 10 道可答题评出 Accuracy 0.975、Faithfulness 1.000、Context Recall 1.000。毛利率题 Accuracy 为 0.75，回答给出的参考数值为 94.06%。[原始响应](../reports/retest-20261204132648-http.json) · [各题分数](../reports/retest-20261204132648-scores.json)

299 道限定公司和年度的搜索题中，293 道在前 3 条命中标注原文。补充的 4 道问答中，主服务有 1 道中兴通讯营收题回退到本地摘录，数值和引文校验通过；同题在修复预览实例通过了生成模式验收。[搜索明细](../reports/retest-20261204132648-holdout.json) · [主服务](../reports/retest-20261204132648-extra.json) · [预览实例](../reports/retest-20261204132648-preview-extra.json)

## 2026-12-04 复核

| 验证对象 | 本次结果 | 运行范围 |
| --- | --- | --- |
| HTTP 问答与搜索分页 | 13/13 题业务状态和引用检查通过，10/10 道可答题的正文及最终引文均覆盖参考数值；越界分页返回空摘要 | 100 份年报，strict，单工作进程验证实例。[原始响应](../reports/review-verified-http.json) |
| Ragas 语义评分 | Answer Accuracy 0.975，Faithfulness 1.000，Context Recall 1.000 | 10 道已知可答题。前两项评价问答正文，后一项评价搜索前三条摘录。裁判为 DeepSeek Flash，与生成器同模型。[逐题评分与项目门槛](../reports/review-verified-scores.json) |
| 全文搜索 | 299 道题的前三条可见摘录，修复前 132 道命中标注原文，修复后 293 道命中；6 道仍未命中 | 52 份年报，显式传公司和年度，标注由报告原文自动生成。其他页可能也包含答案。[修复前](../reports/framework-search-holdout.json) · [修复后](../reports/framework-fixed-holdout.json) |
| 外部 CFQA | 30/30 道应答或拒答状态符合标签；可答的 15 道均命中上游参考页，Ragas Answer Accuracy 均分为 0.967 | 冻结公开题，独立索引，本地摘录回答，可答题均来自海天味业 2022 年报。独立人工判分待完成。[参考答案与回答](../reports/review-current-cfqa.json) · [语义评分](../reports/review-current-cfqa-semantic.json) |
| 真实 LLM 并发 | 四槽、8 个并发客户端、32 次热请求，成功 32 次，4.142 次/秒，P95 2.394 秒 | 既有分档短测。代码缺省两槽，本机主服务配置四槽；检索缓存已预热。[各档实测与内存](../reports/worker-scaling.md) |

**能从错误样本看出的边界。** 比亚迪的年度总额与分季度收入同在第 11 页，必须核对表头和所选行。修复后，比亚迪全年营收、茅台研发人数和空分页摘要分别有重复实测。中兴通讯表中的括号百分数、万华化学表中的负变动也经过实机核验。另一个例子是 CFQA-2273：检索命中了权益性投资工具所在页，但摘录的后两列留空，上游答案明确给出了两项零值，语义裁判只给 0.5 分。[重复请求](../reports/framework-fixed-repeats.json) · [四题扩展验收](../reports/review-verified-live.json)

**排序的开销。** 在加入财务行重排时，同机各发 500 个限定公司与报告期的搜索请求，4 个并发客户端，两个版本均成功 500 次。成功吞吐从约 193 降至 132 次/秒，P95 从 34.3 升至 59.5 毫秒。这组短测对应搜索排序修改，和问答进程池压测分别计量。

本轮完整运行 pytest 通过 395 项；Ruff、Mypy 和离线依赖锁检查通过。跨模式测试覆盖本地流程、strict 两种生成配置、multi 和 crag 的共同入口行为，比较术语直答、范围拒答及缺少报告年度时的状态、正文和引用。[契约测试](../tests/test_agent_pool.py)

生产入口统一为 RAGService，Agent 模式唯一分派器为 core/execution.py。默认 strict 一次调用完成来源选择和回答；关闭 combined 仅用于兼容对照。multi/crag 是显式实验配置，保留工具规划、计算账本和反思，不强求它们与 strict 的正例文字完全一致。所有模式共用输入护栏、来源范围、逐字引文检查和预算规则，跨模式回归验证共同拒答契约。

## 并发与部署

默认 RAG_AGENT_WORKERS=2、RAG_AGENT_QUEUE_CAPACITY=8、RAG_AGENT_QUEUE_SECONDS=5。每个槽独占一个进程/Pipe；单 Runner 还有重入锁作为防御。回复必须同时匹配 trace_id 和问题；排队计入总时间预算，拥塞返回 HTTP429/Retry-After。进程超时只重建本槽。关闭期间拒绝新租约并唤醒等待请求。每个进程单独持有模型/索引，增加进程数会增加内存/GPU占用，最多配置8个；8槽属于需要内存验证的实验配置。

本地摘录路径并发、Agent进程隔离替身测试、真实LLM并发测量分别报告。替身测试证明通信隔离与超时行为，不证明LLM生产QPS。单机进程池也不构成多机调度、用户隔离或鉴权系统。

## 依赖边界

保留 LangChain Core 的文档、VectorStore、ChatModel接口以及 LangGraph 状态图。PDF直接读取pypdf原文，HNSW适配只依赖 Core；RRF直接对已计算名次做等权求和，基础依赖移除langchain-community/classic。MCP/Redis属于platform扩展，OpenVINO属于acceleration扩展。旧虚拟环境可能仍有已移除的包；新的安装以uv.lock的项目依赖闭包为准。

## 指标与版本

100份报告、24,365页、68,459块描述的是全文数据范围。30题Hit@3 100%是历史摘录回归；577题银标报告对应其JSON中的检索算法版本，不自动归属于后续代码。CFQA属于公开外部留出评测，抽样者看过样例，不能称为人工密封盲测。检索命中、状态匹配和模型评分均不能充当人工语义正确率。

运行 `python scripts/project_status.py` 生成 reports/project-status.json，记录源码文件哈希、Git基线、索引代次/清单哈希，历史报告单独标记未按当前源码复验。以后抓取问答报告同时写入provenance。记录工作区哈希是因为未提交改动不能仅用HEAD标识版本。历史原始JSON不重写为“当前成绩”。

## 独立人工复核流程

执行 `python scripts/prepare_human_review.py prepare --capture reports/hardening-http.json --directory reports/human-review-current`，冻结当前捕获的问答，打乱顺序，输出 answers.json、空白ratings.csv、manifest.json。协调者保管coordinator-key.json，不向评审展示自动分数或参考答案。评审应独立打开原报告页核对，不能仅阅读引文或让项目LLM代打分。

本批题已用于开发，必须称“已知开发题的独立人工复核”，不能称“独立未见测试”。真正的泛化评估需由未参与开发的人另选公司/问题，预先冻结题集与标准，开发者在评测前不得据此调参。此机制不会把已知题换个名称当作盲测。

每题填写 reviewer 和判分依据 notes；correctness（问题是否完整答对）、grounding（结论是否被原报告支持）、scope_units_period（主体/单位/合并口径/期间）、refusal（应答/拒答是否合理），各项0=错误、1=部分正确、2=完全正确；不适用填NA，不能全填NA。人员问题必须明确报告年度，财务题必须核对表头及单位。建议两名独立评审各保存一份表，分歧由第三人核对，不以模型分数仲裁。

执行 `python scripts/prepare_human_review.py score --directory reports/human-review-current` 汇总。空白、漏题、重复题、未写评审人/依据或篡改答案包均拒绝汇总；全NA项目均分为null。生成状态为human_review_submitted，不自动等同项目通过；业务验收需检查错误题和评审过程。当前尚无人填写评分，因此人工正确率为空。

执行槽扩展的实测与本机运行配置见 [2/4/8槽对比](../reports/worker-scaling.md)。
