# 100 份财报全文向量化与分块评测（2026-12-03）

100 份财报的全部已有非空文本页已接入向量问答，服务在本机 8765 生效。原始 PDF、来源链接和抓取记录保留，直接复用档案内的已抽取文本。

## 最终配置与覆盖

| 项目 | 结果 |
|---|---:|
| 报告 | 100 份 |
| 原文页面 | 24,365 页 |
| 向量块 | 68,459 个 |
| 分块 | 表格行边界优先，384 token / 重叠 64 token |
| 模型 | bge-small-zh-v1.5，512 维、L2 归一化 |
| 推理 | OpenVINO，Intel Arc 140V GPU，float16 计算 |
| ANN | FAISS HNSW，M=32、efConstruction=200、efSearch=128 |
| 生成 | 已有 DeepSeek Flash 接口，strict Agent |

本版索引目录为 data/index/30ce65ce5921411a9841913c2ad6c57b，CURRENT 原子指向完整版本；旧索引目录保留。全部索引文件合计约 674.7 MB，原始 PDF 与向量大文件不纳入 Git。

旧的 30 个核验摘录仍保留作回归样本；同公司年度已有全文时，统一加载器采用完整报告，避免重复入库。API 的问答公司与年度列表根据新索引生成，覆盖 38 家公司、2023–2025 年。全文搜索继续使用 SQLite FTS5，其报告与向量索引采用一致的报告 ID，目录合并保留物理页数。

## 比较方案与选择规则

这是四种实用配置组合的比较，长度单位和边界策略同时变化，不能将差异全部归因于某一个因素。所有方案使用同一 BGE 模型、HNSW 参数、BM25、MMR 和财务口径规则。

比较语料包含全部 100 份报告的 821 个页面：指标依据页、同报告关键词干扰页及分散普通页。冻结 577 个来源定位题，覆盖收入、归母净利润、经营现金流、每股收益、资产和研发投入；19 家公司用于开发，另 19 家公司保留作验证，共 278 / 299 题。

标签由原文会计科目与数值区间自动提取，是银标；不等于独立人工判定的答案正确率。验证集也用于工程诊断，后续指标不作为未见数据泛化或独立盲测证明。生产检索代码不读取题库、标准数字或预期页码。

预先设定的综合质量分为：45% 指标行完整命中@3 + 35% 摘录覆盖@3 + 15% 指标行 MRR@3 + 5% 目标页命中@3。开发集综合分落在最佳值 0.005 以内时，依次优先更低截断率、更少块数，再比较延迟。最终选择不依据保留集最高分。

| 配置 | 大小 / 重叠 | 样本块数 | 开发综合分 | 验证指标行命中@3 | 模型截断率 |
|---|---|---:|---:|---:|---:|
| 固定字符窗 | 500 / 100 characters | 2,669 | 98.031% | 99.666% | 0.187% |
| 标题/自然段字符窗 | 500 / 100 characters | 2,754 | 97.923% | 99.666% | 0.000% |
| 句段 token 窗 | 256 / 48 tokens | 3,927 | 97.662% | 99.666% | 0.000% |
| 表格行边界 token 窗（选用） | 384 / 64 tokens | 2,596 | 97.698% | 99.331% | 0.000% |

固定字符窗的开发综合分略高，但存在模型输入截断。其余三个方案均无截断且在综合分容差内，表格边界方案样本块数最少，因此选用。它优先保持多行会计科目与紧随的数值行，超长单行仍受 token 上限约束，通过重叠和父页原文保留可核查的上下文。

全量 256-token 试验形成 102,948 个块；最终方案为 68,459 个，减少 33.5%。这次选择是质量、模型上下文限制和索引成本的折中，并未证明它适合所有开放式分析任务。

原始比较：[chunking-comparison.json](chunking-comparison.json)，冻结题：[archive-chunking.jsonl](../data/eval/archive-chunking.jsonl)。缓存冷热会影响编码时间和短测延迟，因此构建耗时不用于宣称普遍性能倍数。

## 完整索引上的最终验收

| 检查 | 结果 |
|---|---:|
| 原文覆盖遗漏 | 0 |
| 字符偏移 / 原文子串错误 | 0 |
| 嵌入输入被截断 | 0 |
| 最大嵌入输入长度 | 444 / 512 token |
| 跨公司或年度返回错误 | 0 |
| HNSW Recall@20（100 份报告各一题，对照精确向量检索） | 99.90% |
| 577 题目标页命中@3 | 97.92% |
| 577 题完整指标行命中@3 | 96.71% |
| 577 题摘录覆盖@3 | 96.88% |
| 检索阶段 P95 | 69.3 ms |

检索计时包含范围过滤、HNSW、BM25、表格候选与 MMR；查询向量已缓存，不含冷编码和 LLM。ANN 邻居召回、来源定位命中、答案正确率和 HTTP 吞吐是不同指标。这里没有进行 LLM 并发或 24 小时稳定性验收。

306 项 Pytest 通过，Ruff、Mypy 通过，uv lock --check --offline 通过。新增回归包括源文件变更阻止发布、全文替代旧摘录、持久化词项加载、分块偏移与覆盖、批量编码中断续跑、母公司与合并范围、指标跨行、单段引文内排版空白兼容。

原始完整验证：[full-archive-evaluation.json](full-archive-evaluation.json)。

## 完整财报带来的检索修复

第一次全库试验暴露了语料扩大后的口径问题：母公司报表、分项附注和年度汇总中有大量相同指标名称。高 ANN 近邻召回不保证候选具备正确会计口径。

增加了通用财务行辅助召回与口径优先级：普通公司年度总额问题优先年度汇总及明确的合并报表；显式母公司问题优先母公司。按原文位置区分同页不同报表，跨行科目与数字必须落在连续块内。产品、分部、比例、季度、资本化及多指标等限定问题保留原有混合检索，不能强制套用年度总额。

这一规则对本组结构化财务问题贡献较大，不能将接近 99% 的样本来源定位指标归因于 HNSW 或分块本身。修复后重新比较四种方案，保持共同检索流程一致。原始问题结果保存在 [首次全库结果](full-archive-evaluation-initial.json)，相同 256-token 索引的口径修复结果保存在 [口径修复对照](full-archive-evaluation-context-256.json)。

引文仍要求原文连续子串；充分性检查仅在每段真实引文内部忽略 PDF 排版空白，不能跨引用拼接指标。

## 编码与启动成本

CPU 版 PyTorch 保留为默认可移植后端，本机批量任务显式使用 OpenVINO GPU。两种后端采用独立模型签名和向量缓存，查询与文档编码保持同一后端。BGE 继续使用 CLS 池化和 L2 归一化，模型权重来源不变。

另用跨 97 份报告的 128 个页面样本核对后端，最小余弦一致性为 0.99999857，平均为 0.99999917。该组 CPU 编码 7.11s、GPU 编码 1.21s；这是有限本机样本，不代表完整任务或生产吞吐。

编码逐批落盘，已完成批次可复用。词项在构建时生成并持久化，服务启动不用重新对全部原文分词；按范围缓存 BM25，减少逐问重建。启动时流式核对原始页面与元数据摘要，不重新分块全部文本。

参考：[OpenVINO PyTorch 转换](https://docs.openvino.ai/2026/openvino-workflow/model-preparation/convert-model-pytorch.html)、[FAISS HNSW 参数](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)。本机样本原始记录：[embedding-acceleration.json](embedding-acceleration.json)。

## 真实 LLM 问答

| 问题 | 模式 | 本地引用数值校验 | HTTP 耗时 |
|---|---|---|---:|
| 中兴通讯2024年营业收入是多少？ | llm_extractive | 通过 | 7.34s |
| 宁德时代2025年营业收入是多少？ | llm_extractive | 通过 | 0.55s |
| 恒瑞医药2025年研发投入是多少？ | llm_extractive | 通过 | 1.45s |
| 万华化学2024年基本每股收益是多少？ | llm_extractive | 通过 | 0.65s |

四条均完成真实模型调用，引用属于目标公司年度的本地完整报告，包含被冻结的原文数值；没有把网页补检或本地回退当作模型调用成功。它们是有限实机验收，不是广泛人工答案准确率。全文搜索与 Redis 会话接口均正常，服务完成 Agent 预热。原始记录：[full-archive-live.json](full-archive-live.json)。

## 配置与复现

本机 .env 已启用以下设置；密钥沿用现有配置，不纳入 Git：

```dotenv
RAG_VECTOR_INCLUDE_ARCHIVE=true
RAG_CHUNK_METHOD=table_tokens
RAG_CHUNK_SIZE=384
RAG_CHUNK_OVERLAP=64
RAG_EMBEDDING_BACKEND=openvino
RAG_EMBEDDING_DEVICE=GPU
RAG_EMBEDDING_BATCH_SIZE=64
RAG_ENABLE_LLM=true
RAG_ENABLE_AGENT_LOOP=true
RAG_AGENT_MODE=strict
```

```powershell
uv sync --locked --extra dev --extra platform --extra acceleration
.\.venv\Scripts\python.exe scripts/compare_archive_chunking.py --build
.\.venv\Scripts\python.exe scripts/evaluate_full_archive.py
.\.venv\Scripts\python.exe scripts/verify_full_archive_live.py
```

最后一条会真实调用已配置 LLM，产生提供方用量。分块对比与完整检索评测不调用付费 LLM。扩充到其他报告总数时，给对比脚本传 --expected-reports；日常重建可使用 invest-rag build。普通单元测试隔离本机模型及全文启用状态，verify.ps1 在全文模式下使用新的全报告验证题，旧摘录实验报告保留。

GPU 后端依赖本机 Intel 驱动和 acceleration 可选依赖；切回 torch 时须用该后端重建索引，不能混用缓存或查询向量。未进行 OCR，扫描图像页及复杂跨页分析不在本次验证范围内。
