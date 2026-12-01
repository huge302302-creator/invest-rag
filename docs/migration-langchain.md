# LangChain与LangGraph迁移记录

S2以提交a80200e的S1结果为基线，逐步迁移读取、存储与检索、模型调用和编排。每步先核验原文、来源、质量指标与接口契约，再进入下一步。

## 固定依赖

uv.lock固定langchain-core 1.8.5、langchain-community 0.4.2、langchain-classic 1.1.0、langchain-text-splitters 1.2.0、langgraph 1.2.24。护栏、路由、相关性门控、Session与AnswerResponse沿用S1实现。

## 读取与分块

PyPDFLoader通过SourcePDFParser读取原始pypdf文本。默认LangChain解析器会strip页首尾空白，适配器完整保留原文与物理页码，使已有字符位置仍能在父页定位。

SourceTextSplitter实现TextSplitter接口，调用既有标题与自然边界规则，并将start、end、section显式放入Document元数据。处理重复正文与相同标题时，偏移来自切分过程。

默认语料的98个分块和CFQA全文的534个分块，经新读取与分块路径重建后，序列化指纹均与S1索引逐字节一致。新增PDF空白保持、重复章节偏移测试。langchain-community当前会发出弃用提示，该依赖由任务书所用PyPDFLoader引入，版本与来源已锁定。

## 存储与检索

待迁移。FAISS元数据过滤需要在检索前筛选子集，序列化继续使用版本清单与文件校验。RRF权重、常数、候选ID和并列顺序以S1为准。

## 模型与编排

待迁移。模型异常及无效引文的回退结果、trace步骤、会话记录和ask签名均纳入对照。
