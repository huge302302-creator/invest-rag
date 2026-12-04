> 本文保留阶段设计/验收的历史配置和数字，不代表当前全文规模或当前源码成绩。当前执行模式、依赖与人工评审状态见 [当前工程基线](current-baseline.md)；版本快照见 `reports/project-status.json`。

# LangChain与LangGraph迁移记录

S2以提交a80200e的S1结果为基线，逐步迁移读取、存储与检索、模型调用和编排。每步先核验原文、来源、质量指标与接口契约，再进入下一步。

## 固定依赖

uv.lock固定langchain-core 1.8.5、langchain-community 0.4.2、langchain-classic 1.1.0、langchain-text-splitters 1.2.0、langgraph 1.2.24。护栏、路由、相关性门控、Session与AnswerResponse沿用S1实现。

## 读取与分块

PyPDFLoader通过SourcePDFParser读取原始pypdf文本。默认LangChain解析器会strip页首尾空白，适配器完整保留原文与物理页码，使已有字符位置仍能在父页定位。

SourceTextSplitter实现TextSplitter接口，调用既有标题与自然边界规则，并将start、end、section显式放入Document元数据。处理重复正文与相同标题时，偏移来自切分过程。

默认语料的98个分块和CFQA全文的534个分块，经新读取与分块路径重建后，序列化指纹均与S1索引逐字节一致。新增PDF空白保持、重复章节偏移测试。langchain-community当前会发出弃用提示，该依赖由任务书所用PyPDFLoader引入，版本与来源已锁定。

## 存储与检索

ScopedFAISS继承LangChain FAISS接口，在向量搜索前筛出元数据子集并构建子索引，支持标准as_retriever的filter参数。IndexStore继续负责版本清单与文件校验，原有索引可直接加载。

双路已召回的名次作为Runnable输入EnsembleRetriever，RRF权重设为1与1，常数保持60，以候选ID去重。Hit继续记录原分数尺度，并列分数按稳定chunk ID排序。加权融合、MMR与门控沿用原规则。

这一子步骤112项测试通过，mypy覆盖41个源文件。开发集的质量指标、答案与来源仍等于S1；CFQA30题的完整答案、引用及trace步骤经去除观测时间与随机ID后，与首轮记录相等。结果在reports/s2-retrieval-equivalence.json。

## 模型与编排

EvidenceChatModel封装现有OpenAI兼容客户端，保留请求参数、消息内容和客户端替身。ChatModel与引文解析组成Runnable链，通过with_fallbacks捕获提供方异常及无效引用，回退到原本地摘录。充分性检查继续由原逻辑执行，API错误名称出现在原格式提示中，密钥使用SecretStr字段并排除序列化。

模型与引文回退相关原测试全部通过，mypy覆盖42个源文件。在线付费API兼容性仍待实际调用验证。

RAGWorkflow将原编排迁入LangGraph StateGraph。每次请求创建独立状态，按原顺序执行route、input_guardrails、retrieval、gate、document_guardrails、coverage_check与generation，概念题走glossary_answer，拒答直接终止。会话与指标仍在ask外层处理，不引入持久化检查点。

```mermaid
flowchart LR
    route --> input_guardrails
    input_guardrails -->|概念| glossary_answer --> END
    input_guardrails -->|检索| retrieval --> gate --> document_guardrails
    input_guardrails -->|拒答| END
    document_guardrails -->|证据可用| coverage_check -->|覆盖完整| generation --> END
    document_guardrails -->|不足或注入| END
    coverage_check -->|覆盖不足| END
```

最终验收115项测试通过，ruff、mypy通过。新增3项节点测试覆盖概念直答、输入注入提前终止、公司与年份配对覆盖拒答。E1–E9重新实测，包括本地真实CrossEncoder的E7，以及独立CFQA索引30题。

scripts/check_migration.py以a80200e为基线，逐字段核对完整回答、引用、trace步骤与所有指标，只去除时间戳、耗时和随机请求标识。全部相等，证据在reports/s2-equivalence.json。脚本同时检查受保护模块、原评测脚本和网页未改，ask方法签名与正文的AST相同。

本阶段最大的意外是框架默认实现会改变原文空白与过滤时机。先验证这些细节再迁移，保住了字符偏移、稀有主体召回及原有门控。已有指定配对与会话压缩问题未混入本次迁移修复，后续能力变更应另立评测。
