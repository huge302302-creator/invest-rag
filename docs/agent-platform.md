> 本文保留阶段设计/验收的历史配置和数字，不代表当前全文规模或当前源码成绩。当前执行模式、依赖与人工评审状态见 [当前工程基线](current-baseline.md)；版本快照见 `reports/project-status.json`。

# InvestRAG：Planner、MCP、Redis分层记忆与CRAG适配

本次按用户新增的八项架构要求实现，分支为feat/agent-platform。默认本地模式和原Session保持兼容，完整模式由start-platform.ps1显式启用。2026-12-02已在本机Docker/WSL 2上启动真实Redis 8.2.11并完成记忆、AOF重启恢复与MCP跨进程追问验收；早期TCP协议模拟器记录单独保留。

| 要求 | 实际实现 | 主要代码 |
| --- | --- | --- |
| LangGraph | 路由、输入护栏、规划、工具执行、生成、反思及拒答的状态图；crag复用多工具图并覆盖纠正逻辑 | core/workflow.py、core/multi_agent.py、core/corrective.py |
| LangChain | PDF读取与切分、FAISS适配、RRF融合、ChatModel接口 | data/documents.py、indexing/vectorstore.py、retrieval/fusion.py、generation/model.py |
| Planner | 模型逐步选择五类工具、参数、子问题及依赖；结构化JSON经过白名单校验 | generation/planner.py、tools/registry.py |
| MCP | 官方Python SDK 2.3.0，5个工具、1个资源；stdio和Streamable HTTP入口 | interfaces/mcp_server.py |
| Redis | redis-py 8.2.0，JSON快照、TTL、WATCH事务、命名空间、容量限制、过期及并发冲突检查 | memory/persistence.py |
| 分层记忆 | L1近期轮次、L2压缩摘要、L3历史事件召回，进入真实追问消解与模型上下文 | memory/layered.py |
| RAG与评测 | 本地及巨潮报告、混合检索、门控、逐字引用；E1–E13、CFQA、MCP和记忆集成检查 | retrieval/、scripts/evaluate*.py、scripts/check*.py |
| 自我反思与CRAG适配 | correct/ambiguous/incorrect检索评价、受限纠正、原文窗精炼、最终引用反思及再次硬校验 | generation/corrective.py、tools/corrective.py、core/corrective.py |

表中路径均相对于src/invest_rag，脚本路径相对于项目根目录。SDK和客户端版本为本轮实际安装及验证版本。

```mermaid
flowchart TD
    Client[MCP客户端 / Web / CLI] --> Memory[会话消解与分层记忆]
    Memory <--> Redis[可选Redis JSON快照与TTL]
    Memory --> Guard[输入护栏]
    subgraph Graph[LangGraph工作流]
      Guard --> Planner[Planner选择工具和依赖]
      Planner --> Tools[受限工具执行节点]
      Tools --> Retrieve[LangChain适配的RAG / 巨潮 / 行情 / 计算器 / 术语]
      Retrieve --> Grade[CRAG三态评价与连续原文窗]
      Grade -->|correct| Evidence[可用于回答的证据]
      Grade -->|ambiguous或incorrect| Correct[丢弃最终候选并反馈规划器]
      Correct -->|尚有纠正机会| Planner
      Correct -->|网页纠正后仍不足| Refuse[证据不足拒答]
      Evidence --> Select[候选编号选摘]
      Select --> Headers[独立补引单位与年度表头]
      Headers --> Validate[原文与覆盖硬校验]
      Validate --> Reflect[LLM最终反思]
      Reflect --> Recheck[再次validate_selections]
      Recheck --> Answer[AnswerResponse与完整trace]
    end
    Answer --> Record[记录会话与持久化]
    Record --> Memory
    Graph --> Eval[E1–E13 / CFQA / 协议及记忆测评]
```

检索评价和精炼是工具执行节点内的实际步骤，分别记录retrieval_evaluation与knowledge_refinement事件。Planner仍负责决定下一步。这里没有把每个trace事件都宣称为独立的LangGraph节点。

## 分层记忆与Redis

| 层 | 内容及预算 | 用途 |
| --- | --- | --- |
| L1 recent | 最多4轮，1600字符滑窗预算 | 当前公司、年度、指标继承 |
| L2 summary | 最多1500字符，旧轮次仅压缩一次 | 较早对话的确定性摘要 |
| L3 episodic | 热事件最多32条且总计12000字符；Redis逐轮历史不随热窗口裁剪，召回最多2条 | 按问题词面匹配已回答且有来源标签的历史事件 |

模型上下文合计最多5000字符。拒答轮次不进入L3。历史和摘要只用于理解提问，不能充当财报证据，回答仍须重新经过检索及引文校验。L3属于会话历史事件记忆，可通过Redis跨进程恢复；未实现跨用户永久画像。

RAG_MEMORY_BACKEND支持legacy、layered、redis。legacy为旧版兼容后端；layered为进程内三层记忆；redis保存三层快照、永久检查点和逐轮历史。当前默认工作快照TTL为0，即不自动过期；即使显式设置工作快照TTL，永久检查点和历史日志也不设TTL。会话总数增加不再删除旧记录。JSON快照有150KB上限，历史另存逐轮日志；恢复验证版本、会话ID与字段。保存使用WATCH事务与revision。明确删除只作用于指定会话。检索缓存使用独立Redis进程，详细边界与实测见[长期记忆与缓存隔离](redis-memory-cache.md)。

服务端Redis故障返回503，写冲突返回409。显式选择Redis后，启动时无法连接就报错，不静默切成进程内记忆。API可用GET /api/session/{id}/memory查看层数、TTL等状态，返回内容不包含Redis连接串。

## CRAG与反思

实现参考[CRAG原论文](https://arxiv.org/abs/2401.15884)及[作者代码](https://github.com/HuskyInSalt/CRAG)的检索质量评价与纠正思想。当前评价器使用已配置的DeepSeek，标签为correct、ambiguous、incorrect，精炼采用最多600字符的连续原文窗，保留逐字校验和原始偏移。论文的训练评价器和实验模型未在本项目训练。

correct证据继续进入原文选摘；ambiguous及incorrect证据保留在审计快照，确认前不进入最终引用。规划器接收评价反馈，同一公司年度最多一次网页纠正；纠正后仍无已确认的证据，直接返回insufficient_evidence。总工具次数、检索、token预留和墙钟预算仍执行原限制。网页只访问既有白名单财报来源。

检索评价与最终反思分别记录。最终反思看到原文、来源元数据、单位补引和计算账本，批准后仍执行原validate_selections。所有原有输入、文档注入、作用域和门控检查保留。计算器只接受已通过correct评价的来源数字。

## 运行

安装可选平台组件及开发检查依赖：

```powershell
cd C:\forwork\ai\invest-rag
.\.venv\Scripts\python.exe -m pip install -e ".[dev,platform]"
# 本机PyPI网络不可用时，可显式选择镜像：
# .\.venv\Scripts\python.exe -m pip install -e ".[dev,platform]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

确认本地.env已有RAG_LLM_BASE_URL、RAG_LLM_MODEL、RAG_LLM_API_KEY；密钥保留本地。运行完整模式会使用该模型。

真实Redis需要已有Redis服务，或具备Docker环境后执行：

```powershell
docker compose -f compose.redis.yaml up -d redis redis-cache
.\start-platform.ps1                          # Redis三层记忆 + Planner + CRAG + Web/API
# 没有Redis服务时显式选择进程内三层记忆：
.\start-platform.ps1 -MemoryBackend layered
```

本机已安装Docker Desktop 4.101.0与WSL 2，记忆Redis绑定127.0.0.1:6379，包含持久化卷、AOF always、noeviction、健康检查及unless-stopped重启策略。缓存Redis独立绑定127.0.0.1:6380，允许LRU淘汰。本地.env已设置RAG_MEMORY_BACKEND=redis、RAG_MEMORY_TTL_SECONDS=0并启用900秒检索缓存；模型密钥未变更。Docker Desktop需处于运行状态。

本轮Docker Hub直连返回EOF，按[DaoCloud镜像服务说明](https://github.com/DaoCloud/public-image-mirror)拉取并标记为本地redis:8.2-alpine，然后使用--pull never启动；未修改Docker全局代理。镜像摘要为sha256:da23c2478319ceb4903857d77a2fd7aa5137d9e9d4c8165dafbacedac6403e95，来源及摘要保存在reports/redis-restart-live.json。若后续需要重新下载，可执行：

```powershell
docker pull m.daocloud.io/docker.io/library/redis:8.2-alpine
docker tag m.daocloud.io/docker.io/library/redis:8.2-alpine redis:8.2-alpine
docker compose -f compose.redis.yaml up -d --pull never redis
```

若已打开的终端找不到docker，重新打开终端；本机也可使用完整路径C:\Users\27425\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe。此轮命令仅为当前进程补充PATH，未重写系统环境变量。

命令行、MCP与检查：

```powershell
.\.venv\Scripts\python.exe -m invest_rag.interfaces.cli ask "贵州茅台2024年营业收入是多少？" --agent --agent-mode crag --json
.\start-platform.ps1 -Mcp -MemoryBackend layered
# 或单独启动MCP，模式与后端由环境变量/.env决定：
.\.venv\Scripts\python.exe -m invest_rag.interfaces.mcp_server
# MCP HTTP入口，默认只绑定本机：
.\.venv\Scripts\python.exe -m invest_rag.interfaces.mcp_server --transport streamable-http --port 8766
```

MCP工具为invest_ask、invest_corpus、invest_memory、invest_forget_session、invest_capabilities，资源为invest://corpus。客户端配置样例为mcp-config.example.json，样例完整模式需要真实Redis可用。CLI可通过--session-id new创建会话，配合--json获取ID；跨CLI进程继续同一会话须使用Redis后端。

MCP作为对外接入层，外部Agent可以调用InvestRAG完整工作流；内部Planner通过既有五工具白名单注册表执行操作。官方Client脚本演示外部调用与会话追问。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_corrective.py --output reports/e13-new-run.json
.\.venv\Scripts\python.exe scripts/check_mcp.py --agent --output reports/mcp-new-run.json
# 真Redis下关闭并重建MCP服务，再以同一会话ID追问；完成后删除测试会话：
.\.venv\Scripts\python.exe scripts/check_mcp.py --agent --memory-backend redis --output reports/mcp-redis-new-run.json
.\.venv\Scripts\python.exe scripts/evaluate_layered_memory.py --output reports/memory-protocol-new-run.json
# 真Redis独立验收，连接串读取本地.env；只清理随机测试命名空间：
.\.venv\Scripts\python.exe scripts/evaluate_layered_memory.py --live-redis --output reports/layered-memory-live.json
.\.venv\Scripts\python.exe scripts/check_platform_regressions.py
```

检查脚本保护已有实测文件，重复运行需指定新的--output。MCP官方接口用法见[官方服务器SDK](https://py.sdk.modelcontextprotocol.io/)与[官方客户端说明](https://py.sdk.modelcontextprotocol.io/client/)，Redis连接和客户端用法见[Redis官方文档](https://redis.io/docs/latest/develop/clients/redis-py/)。

## 本轮验收

- E13真实DeepSeek+BGE：8/8自动任务通过，来源校验失败0，无证据负例未硬答。26次模型调用，输入36848、输出677 tokens，平均4690.625 tokens/问。实际观察到correct 6次、incorrect 2次，ambiguous分支由针对性测试覆盖。结果为reports/e13_corrective_verified.json，首轮7/8失败记录保留在e13_corrective_first.json。
- MCP真实stdio子进程、官方Client、BGE、DeepSeek、Planner、CRAG与带记忆追问链路通过，结果为reports/mcp-crag-verified.json。协议单测另覆盖输入约束、拒答、资源读取、会话删除及不存在会话。
- Redis历史TCP协议模拟记录为reports/layered-memory.json，live_redis_verified仍为false。真实Redis独立验收为reports/layered-memory-live.json，20轮后恢复出4轮近期、1319字符摘要及16条历史事件，TTL、冲突与定向删除等7/7检查通过，live_redis_verified为true。
- 真实Redis进程重启后AOF恢复5/5检查通过，记录为reports/redis-restart-live.json。MCP→DeepSeek→CRAG→Redis链路10/10通过；第一次问答后退出MCP服务，新stdio子进程恢复原会话并完成追问，记录为reports/mcp-crag-redis-live.json。两轮检查仅确认协议、自动状态、引用存在及主体继承，不作为独立财务语义评测。
- Web/API已使用Redis后端，独立客户端写入的测试会话可通过HTTP读取并定向删除，7/7检查通过，记录为reports/redis-web-live.json。本次相关18项记忆/MCP测试通过；src运行时代码未修改，记录见reports/redis-live-code-manifest.json。
- 默认本地E1–E6、E8、E9及CFQA30题已实际复跑，与升级前完整输出在忽略观测量后相等。E5无证据硬答0/8，E6为15/15；CFQA状态30/30，人工语义正确性仍为空。E10–E12保留冻结记录，本轮没有将它们说成重新运行。
- 214项pytest、ruff与mypy通过，64个源文件类型检查通过。新增原文断言还验证了五粮液金额及单位、宁德时代跨页单位/年度和计算数值的最终引文范围。

完整实测后另补上“直接复用工作流对象时，输入拒答不得沿用上一问的评价记录”的保护，并通过专项及全量测试。该新增无工具分支未在实测结果的工具执行路径中触发；源码差异、覆盖范围及报告摘要保存在reports/platform-code-manifest.json。

自动状态、原文逐字检查和协议模拟都有各自范围。人工抽检尚未完成，8道CRAG开发题也不构成独立盲测。本轮未做多人部署、登录或并发压测。

本轮最大的意外是“无证据”被规划器重复查询变成预算超限。现在网页纠正结束后由确定性代码判断证据耗尽，再保留最终反思及原引用硬校验。
