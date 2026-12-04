# HNSW 与 LLM 启用验收（2026-12-03）

> 本文记录启用初期的 98 块验收；当前已接入 100 份完整财报，见 [全文向量化与分块评测](chunking-study.md)。

本机 8765 服务已启用现有模型接口和 strict Agent，向量检索已从 IndexFlatIP 切换为 FAISS IndexHNSWFlat。代码、索引重建、模型调用和完整测试均已验证。

## 实际配置与范围

- 嵌入模型保持 bge-small-zh-v1.5，512 维、归一化向量；HNSW 使用内积度量。
- HNSW 参数：M=32，efConstruction=200，efSearch=128。
- 本机 .env：RAG_ENABLE_LLM=true、RAG_ENABLE_AGENT_LOOP=true、RAG_AGENT_MODE=strict、RAG_AGENT_WARMUP=true。沿用已有 DeepSeek Flash 账户配置，密钥不写入报告或仓库。
- strict 模式进行本地检索、必要时一次公告补检、LLM 证据选择，继续执行来源范围、逐字引用和充分性校验。多工具规划和 CRAG 模式仍需另外选择。
- 证据问答 /api/ask 使用 HNSW + BM25 + RRF + MMR。当前是 3 份报告的 30 个页级核验摘录，生成 98 个向量块。
- 财报搜索 /api/search 保留 SQLite FTS5，覆盖 100 份完整报告、24,365 个非空页面。此次没有将全部公开报告批量向量化。

## HNSW 实现

构建时生成 HNSW 图并随 JSON/NPY 一同版本化保存。加载时验证索引类型、度量、维度、数量及构建参数，直接复用磁盘图；查询不重建临时子索引。旧 Flat 索引或不兼容的构建参数会明确提示重新 build，本机已经完成重建，旧索引版本保留。

公司、年度、文档类型以预建元数据映射确定允许的行 ID，通过 SearchParametersHNSW 的 IDSelectorBatch 限定可返回范围；各次查询使用独立参数对象，不修改共享图的搜索参数。空范围返回空结果，禁止跨公司或年度回退。

向量路由通过 HNSW 召回；BM25 保留关键词召回。只对两路候选及财务表格行候选计算精确余弦分，供门控与 MMR 使用，不再对全部过滤向量进行矩阵穷举打分。加权融合的归一化也限定于实际候选集。检索缓存算法版本已更新，旧 Flat 结果不会命中新缓存标识。

参数语义与过滤接口参考 [FAISS HNSW 文档](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) 和 [SearchParametersHNSW](https://faiss.ai/cpp_api/struct/structfaiss_1_1SearchParametersHNSW.html)。

## 验证结果

- Pytest：283 passed；Ruff、Mypy 通过。
- HNSW 回归覆盖持久化加载时不重新构图、元数据过滤、跨线程参数隔离、efSearch 调整、旧索引迁移提示、伪装 Flat 文件拒绝、候选限定打分和参数校验。
- 真实 BGE 财务问题：24 个问题各做有范围和无范围搜索，共 48 次，Top-10 邻居相对于精确搜索的平均及最低召回率均为 100%，范围串用为零。这是向量邻居一致性，不等同于答案正确率。
- 业务检索题 30 道：Hit@3、全部来源覆盖@3、证据锚点覆盖均为 100%；13 道护栏题中，8 道不可回答题的错误作答率为零，5 道可回答题全部作答。
- 合成 10,000 条 128 维归一化向量、200 个独立查询：HNSW 平均 Recall@10 为 97.2%，最低单题为 80%；精确查询 P95 为 1.3699ms，HNSW 为 0.7916ms。该测试只衡量本机索引检索，排除嵌入、BM25、HTTP、LLM，不代表生产端到端吞吐。
- 索引存储在该合成集上由约 5.12MB 增至 7.84MB。HNSW 用额外图内存换取近似检索，并不承诺各数据规模都比 Flat 更快。

原始结果：[邻居召回与合成测试](hnsw-retrieval.json)、[业务检索与护栏](hnsw-evaluation.json)。

## 真实 LLM 调用

请求“贵州茅台2024年营业收入是多少？”返回 answered / llm_extractive，DeepSeek Flash 的 evidence_selection 调用真实完成，输入 1,795 tokens、输出 6 tokens、合计 1,801 tokens。HTTP 耗时 5,388.0ms，其中模型调用 5,267.3ms。引用通过范围及原文校验，未通过本地回退冒充模型调用成功。

这是一条真实问答验收，不是 LLM 并发容量测试。当前 /api/ask 仍采用单问题处理锁，其他同时到达的问题会收到 429；HNSW 不改变模型接口延迟和这一并发约束。之前 197 次/秒的结果只属于 /api/search。

原始结果：[模型调用与引用](llm-hnsw-live.json)。主服务已重启并完成 Agent 预热，全文搜索与 Redis 会话接口也已验证可用。

## 配置与复现

```dotenv
RAG_HNSW_M=32
RAG_HNSW_EF_CONSTRUCTION=200
RAG_HNSW_EF_SEARCH=128
RAG_ENABLE_LLM=true
RAG_ENABLE_AGENT_LOOP=true
RAG_AGENT_MODE=strict
```

修改 M 或 efConstruction 后运行 build；只修改 efSearch 则重启服务即可。

```powershell
.\.venv\Scripts\python.exe -m invest_rag.interfaces.cli build
.\.venv\Scripts\python.exe scripts/benchmark_hnsw.py
.\.venv\Scripts\python.exe -m invest_rag.interfaces.cli serve --port 8765
```

已有本机实例正在使用 8765 时，直接访问该实例，无需重复启动。
