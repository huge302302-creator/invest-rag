# InvestRAG 进化进度

按用户提供的《InvestRAG进化任务书》v1.0执行，跳过日历编排，保留阶段前置条件及不退化验收。基线提交为4abdf4d。当前分支为feat/s1-baseline。

| 阶段 | 状态 | 验收情况 |
| --- | --- | --- |
| S1 本地加固 | 自动验收完成，等待独立盲测 | E7真实模型、两组各100次HTTP基准、105项测试、E1–E6/E8–E9不退化检查已完成；盲测等待独立出题人 |
| S2 工作流化 | 待前置验收 | S1独立盲测完成后进入 |
| S3 联网数据 | 待前置验收 | 依赖S2行为一致性验证 |
| S4 单工具反馈环 | 待前置验收 | 依赖S3新增覆盖及护栏验证 |
| S5 多工具Agent | 待前置验收 | 依赖S4及连续三次E11验收 |
| S6 产品化 | 可选 | 根据多人使用需求决定 |

## S1 测量协议

E7使用同一次Retriever.search(top_k=3)计算Top-3来源指标、MMR前候选的MRR@20及检索耗时。原脚本合并两次search的耗时，并读取第二次调用的精排状态，已修正。改动仅增加候选观测，问答入口、护栏和网页契约保持兼容。

HTTP基准分别启动专属本机进程，显式关闭在线LLM。以30条开发题按固定顺序循环，预热30次后串行测量100次完整POST /api/ask，记录HTTP错误、业务拒答、精排实际启用与失败、逐题trace_id、P50及P95。无精排和精排两组顺序运行，避免彼此争用CPU。缓存预热、JSON序列化及客户端往返均在协议中注明。

精排主质量指标采用全部来源覆盖@3，增益按百分点计算。若增益小于2个百分点且HTTP P95至少翻倍，保持默认精排关闭。实验组质量下降时保持无精排的默认路径，复跑默认路径回归后再验收。决策由scripts/decide_rerank.py生成，保留原始测量。

盲测由独立出题人提供。工具与协议已准备，reports/blind_v1.json记录等待状态。生成器不代填盲测数字。来源要求属于任务书S1的验收项。

本阶段最大的意外是E7的宽召回诊断会覆盖Top-3精排观测，导致耗时与精排状态无法对应同一次调用。修正测量口径后才进行收益判断。

## S1 实测结果与剩余验收

- 宿主机pytest为105项通过，ruff与mypy通过，明细在reports/review.json。
- 默认路径的E1–E6、E8–E9质量指标，以及30道开发题的答案文本和来源ID，与4abdf4d逐项相等，记录在reports/s1-regressions.json。
- E7的Hit@3与全部来源覆盖@3从30/30降至29/30，MMR前候选MRR@20从0.9667升至0.9833。退化题为Q02，询问茅台2024年归母净利润。
- 两组各预热30次后串行测量100次HTTP问答。无精排组100次回答、零传输失败；精排组97次回答、3次业务拒答、零传输失败。分位数见reports/p95.json与p95-rerank.json，配置决策见reports/rerank-decision.json。
- 本地.env的RAG_RERANKER_MODEL已置空，恢复无精排默认路径。精排模型保留为显式对照配置。
- 原6题诊断已通过修复后的compare_tasks.py复跑，仍为3/6。指定配对和差额查询属于已知待修任务，结果在reports/comparison-s1-2026-12-01.json。
- S1剩余验收为独立出题人提供30题及可答/不可答标注。题集未提供，reports/blind_v1.json为awaiting_independent_dataset，S2前置条件尚未齐备。

## 后续迁移的兼容性预查

S2任务中的元数据预过滤需要额外适配。核对LangChain Community官方FAISS实现后，可见similarity_search_with_score_by_vector先执行index.search，再遍历结果应用filter。迁移时应保留当前先筛出合格分块、再构建子索引的路径，封装为VectorStore接口，验证稀有主体不会被全库Top-k挤出。[官方FAISS源码](https://github.com/langchain-ai/langchain-community/blob/main/libs/community/langchain_community/vectorstores/faiss.py)

接入器、文本切分器和融合器都要以已有Chunk及Hit契约做适配。PDF页码、原文字符偏移、父页文本、RRF分数和去重标识列入逐题对照。S2尚未开始实现。
