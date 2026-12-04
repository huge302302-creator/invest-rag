> 本文保留阶段设计/验收的历史配置和数字，不代表当前全文规模或当前源码成绩。当前执行模式、依赖与人工评审状态见 [当前工程基线](current-baseline.md)；版本快照见 `reports/project-status.json`。

# 架构与关键取舍

## 分层结构（v0.2）

```text
src/invest_rag/
├── core/          models.py config.py pipeline.py(RAGService 编排)   # 契约与流程
├── data/          documents.py ingest.py manifest.py                 # ① 数据准备
├── indexing/      embeddings.py store.py                             # ② 索引（版本化 + 校验）
├── retrieval/     lexical.py dense.py fusion.py diversity.py         # ③ 检索
│                  service.py(Retriever) rerank.py router.py          #    精排 / 五路分流
├── guardrails/    injection.py scope.py faithfulness.py              # ④ 护栏
├── generation/    gate.py context.py compose.py                      # ⑤ 生成
├── memory/        session.py budget.py compact.py                    # ⑥ 会话与预算
├── observability/ trace.py metrics.py                                # ⑦ 可观测
└── interfaces/    api.py cli.py schemas.py                           # ⑧ 对外契约
```

依赖方向自下而上：interfaces → core.pipeline → 其余各层；guardrails / memory / observability 不依赖 generation。

## 一次问答的完整路径

```mermaid
flowchart TD
  Q[用户问题 + 可选 session_id] --> M[会话指代消解：主体 / 报告期 / 意图继承]
  M --> S[输入护栏：范围越界 / 提示注入] -->|命中| R[拒答 policy_refusal / injection_refusal]
  S --> RT[路由 DIRECT / FACTUAL / FILTER / COMPARE / REFUSE]
  RT -->|DIRECT| G[术语表直答，不检索]
  RT -->|FACTUAL / FILTER| F[元数据预过滤]
  RT -->|COMPARE| F2[按 公司×报告期 逐对检索]
  F --> H[子集 FAISS + BM25 → RRF 融合 → 可选 Cross-Encoder 精排 → MMR/去重]
  F2 --> H
  H --> DG[检索内容护栏：正文夹带指令 → 整条隔离]
  DG --> K[相关性门控 + 请求主体 / 组合覆盖检查] -->|不足| R
  K --> P[证据摘录或 LLM 选摘] --> V[忠实度：引文逐字 + 充分性]
  V --> O[answer / citations / strategy / gate_reason / trace_id]
  O --> T[Trace 分步记录 + Metrics 计数] --> M2[写入会话：预算滑窗 / 超限压缩]
```

## 关键设计

- **护栏分三处**：输入侧（`scope.py` 荐股/预测规则、`injection.py` 改写指令检测）在检索前；检索内容侧（同一 `injection.py` 的文档模式）在门控后整条隔离候选，不进入回答也不进入 LLM 输入；输出侧（`faithfulness.py`）要求引文是连续原文子串，且引文覆盖问题指标锚点。E6 报告三处各自的拦截率与干净语料误拦数。
- **路由是确定性规则**：同一问题必然同一路由，便于复现。DIRECT 只在“概念问法 + 命中内置术语表 + 无公司/报告期”时触发，答案明确标注非入库报告。COMPARE 对 ≥2 个目标按 公司×报告期 逐对检索，每个被请求的组合都有自己的候选，再做组合覆盖检查。
- **精排位置**：RRF 融合之后、门控之前，只重排融合 top-20；模型未配置或未下载时 `NullReranker` 显式跳过并在 trace 记录原因，不会悄悄换模型。
- **会话记忆进入输入而非装饰**：`Session.resolve` 产出的补全提问直接替换原提问进入路由、检索与生成；`context_block()`（压缩摘要 + 窗口内轮次）进入 LLM 输入。E9 验证多轮指代与压缩后指代。未入库主体的追问继续拒答，不会换成已入库公司。
- **预算单位是字符**：没有 tokenizer 依赖，`Budget` 用字符数做滑窗（默认 800 字、至少保留最近 4 轮）；超限部分用确定性抽取式摘要（主体 + 报告期 + 结论前 80 字），不调用 LLM。
- **可观测**：每次问答一个 `trace_id`，`trace.steps` 记录 route / input_guardrails / retrieval / gate / document_guardrails / coverage_check / generation 各步耗时与决策；`/api/metrics` 给出拒答率、延迟分位与各策略计数；`/api/health` 报告实际后端（精排是否启用、LLM 是否配置）。

## 索引与检索流水线（v0.1 起保持不变）

```mermaid
flowchart TD
  A[公开 PDF / Markdown / TXT] --> B[来源核验 + 公司/报告期/类型]
  B --> C[按标题和自然边界分块 500/100]
  C --> D[BGE-small-zh-v1.5 CPU / L2 归一化]
  D --> E[FAISS IndexFlatIP + JSON/NPY]
  Q[用户问题与显式过滤条件] --> F[公司/报告期/类型预过滤]
  E --> F
  F --> G[过滤子集向量检索]
  F --> H[过滤子集 BM25 + jieba]
  G --> I[RRF k=60 / 可对比加权融合]
  H --> I
  I --> J[MMR + 原文重叠/文本去重]
  J --> K[相关性门控 + 请求主体覆盖检查]
  K -->|不足| R[明确拒答]
  K -->|通过| P[子块定位 + 父页上下文]
  P --> L[本地原文摘录 / 可选 LLM 摘录]
  L --> O[答案 + 引用编号 + URL/PDF页码 + 范围声明]
```

## 四模块如何落地

1. **数据准备**：每个页级摘录保留公开来源、报告期和 PDF 页码；块 ID 由文档 ID、页码、字符范围和原文哈希构成。Markdown 先按标题分段，再在自然边界切分；PDF 按页读取，拒绝没有文本层的材料。
2. **索引构建**：真实 BGE 生成 512 维归一化向量。精确内积检索等价于对归一化向量使用余弦相似度，避免小语料引入近似索引参数。模型权重及配置计算签名，索引和查询使用同一签名。
3. **检索优化**：先取符合元数据条件的子集，重新构建轻量 FAISS 子索引并在同一子集计算 BM25。双路各取至多 20 条，RRF 按 `1/(60+rank)` 融合。加权对照先对各路 min-max，再按向量 0.7 / BM25 0.3 融合。MMR λ=0.8，后接重复原文及重叠窗口检查。
4. **生成集成**：先拒绝明显荐股和预测问题，召回后检查稠密相似度 ≥0.48 且有效问题词覆盖率 ≥0.45。多公司/多年度请求必须覆盖各个请求值。默认从父页中截取问题附近至多 900 字符，完整父页用于可选 LLM 的证据选择；最终按父文档去重。可选 LLM 只做证据压缩，验证引用编号与原文子串。

## 边界说明

- **门控不是 CRAG 论文完整复现**：实现的是轻量相关性门控，没有外网补检索、知识精炼评估器或训练后的校正模型。RRF 分数随候选数变化，不直接拿来当绝对相关性阈值。
- **主体解析是有限规则**：能处理入库公司名、茅台别名、常见年份前主体和显式过滤；无法理解所有公司简称、复杂省略及时间表达。“去年”“今年”不会静默换算。重要查询优先使用侧栏公司和报告期。
- **财务表格**：不对金额做隐式单位换算，不把营业总收入和营业收入混成同一指标。问答返回原文，比较时按来源单位和年度列序阅读。跨页表头仍可能需要打开前一 PDF 页核对；复杂表格结构化属于后续工作。
- **引用验证的含义**：能够验证原文确实存在，不能证明引文已经回答了问题，也不能代替事实人工审核。界面显示的是相关性分数，不是概率或投资置信度。
- **MMR 与去重**：MMR 提高多样性但可能降低单主题精度，因此通过 E4 检查代价。字符重叠阈值 30%，词集合 Jaccard 阈值 0.87；这些值是小语料工程参数。
- **拒答策略**：规则式荐股判断覆盖常见表达，不能宣称覆盖所有对抗提示或具备金融合规认证。系统没有交易能力。
- **注入检测是词面规则**：E6 的 15 条对抗样例与“向真实页面追加指令”的隔离测试都是自造回归集，不是盲测；改写、翻译、编码绕过未覆盖。干净语料 98 个父文档零误拦只说明当前语料不触发，不说明任意年报都不会触发。
- **路由与指代是有限规则**：路由靠问法与实体模式，指代靠“无主体即继承上一轮 + 无实词即继承上一轮意图”。多主体轮次后的“它”会继承全部主体；概念直答轮次不产生可继承主体。没有用模型做指代消解。
- **精排负结果**：本地 bge-reranker-base 已用于 E7 实测，Hit@3 与全部来源覆盖@3 均从 30/30 降至 29/30，MMR 前候选 MRR@20 从0.9667升至0.9833。当前默认关闭精排，完整HTTP延迟和配置决策由S1基准记录，详见 `docs/evaluation.md`。首位排序的改善与最终Top-3来源覆盖需要分别检查。
- **充分性检查是下界**：只核对引文是否覆盖问题指标锚点与 ≥50% 实词，不判断语义正确；通过不等于引文足以回答。

## 索引持久化和数据一致性

每次 build 写到新 UUID 目录，完成 JSON、向量、FAISS 文件和文件哈希后，原子替换 `CURRENT` 指针。加载时检查模型签名、分块参数、语料指纹、文件 SHA-256 和维度/条数。不会使用 pickle。旧版本目录不自动删除，便于回退检查。

嵌入缓存以模型签名和输入文本 SHA-256 分目录。查询使用 BGE 检索前缀，文档不使用该前缀。显式过滤但缺少主体/年份的短问题会补入过滤值参与向量编码；BM25 保留原问题。缓存命中时查询耗时不含模型初次加载，评测报告明确注明这一点。

API 使用同步工作线程执行 CPU 推理，并用单请求锁控制并发；本机界面拒绝跨源 POST。没有账户和配额系统，不应将服务直接暴露到公网。批量导入和 build 为本地命令行操作，运行服务时不自动修改语料。

## 参考接口

- [Sentence Transformers 编码接口](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
- [FAISS 索引类型](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
- [BGE-small-zh-v1.5 模型说明](https://huggingface.co/BAAI/bge-small-zh-v1.5)

实验脚本和问答共用同一检索实现，避免评测管线与实际产品不一致。
