# Redis长期记忆与检索缓存

当前采用两个独立Redis进程。只分数据库编号不能隔离Redis实例级内存淘汰，因此记忆与缓存分别占用127.0.0.1:6379和127.0.0.1:6380。配置会拒绝相同主机/端口，即使DB编号不同；首次缓存读写还会核对两个服务的run_id，防止DNS别名指向同一进程。

| 项目 | 长期记忆 | 检索缓存 |
| --- | --- | --- |
| Compose服务 | redis | redis-cache |
| 键前缀 | investrag:memory:v1: | investrag:retrieval:v1: |
| 保留策略 | 永久检查点和逐轮日志不设TTL | 默认900秒 |
| 内存策略 | 256MB、noeviction；满时写入报错 | 64MB、allkeys-lru；允许淘汰 |
| 磁盘策略 | 既有investrag-redis持久化卷，AOF、appendfsync always | 无持久化卷，不启用AOF/RDB |
| 删除条件 | 明确删除指定会话 | 过期、LRU、检索命名空间清理 |
| 故障处理 | 返回错误，不伪装保存成功；回滚进程内本轮状态 | 回退真实检索，正常执行证据校验 |

永久检查点保存当前三层快照；每轮Turn另存到同一会话的history Hash，事务内与快照、revision一起提交。历史日志没有32条上限，也不随会话总数增加被删除。工作快照可独立配置TTL，但永久检查点和日志不随其到期而删除。

近期最多4轮、摘要1500字符、热事件最多32条仍用于限制模型上下文；超出部分存在Redis历史日志中，按问题关键词召回最多2条，与热事件合并后进入最多5000字符的上下文。当前历史召回采用HSCAN和词面匹配，扫描全部历史、仅在内存保留最相关的少量结果；大规模历史尚未建设倒排或向量索引。

日志保留每轮原问题、补全问题、主体/年度、状态、来源标签及回答前120字符，未存完整助手答案与整份原文。来源标签和历史摘要不能作为新财务问题的证据，仍需重新检索和引用校验。拒答也存日志供追溯，但不作为已答事件召回。

升级会保留现有命名空间和卷，为仍存在的旧快照移除过期、建立永久检查点并补入可用历史；升级前已经过期或被原32条窗口裁掉、且未备份的数据无法凭空恢复。滚动升级时选择较新revision，写冲突不会覆盖较新状态。既有数据升级前另备份在本机tmp/memory-backups目录，内容不进入Git。

网页刷新后使用本机localStorage续接当前会话；“新问题”只切换到新会话，不发DELETE。历史会话选择框展示最近100个会话，更早会话可通过GET /api/sessions?offset=100&limit=100分页读取。DELETE /api/session/{id}和MCP invest_forget_session仍表示明确遗忘，会同时删除该ID的工作快照、永久检查点和历史日志，不影响其他会话或检索缓存。当前只用于本机个人服务，没有多用户账户与授权隔离。

## 检索缓存边界

缓存仅保存候选chunk ID、分数、候选次序及精排状态，读取时从当前索引重新取原文。缓存不存最终答案、模型反思或会话上下文；命中后仍需经过原有作用域、门控、注入扫描和引用校验。缓存损坏、超时或不可用时重新检索。网页公告获取已有独立的本地文件缓存，本次Redis缓存作用于已加载报告索引的检索，不缓存行情或公告搜索响应。

缓存键包括补全后的问题、有效公司/年度/文档类型、检索/融合策略、去重参数、top-k、recall-k、RRF/MMR参数，以及语料内容、向量、索引manifest、编码器签名、精排模型与配置的指纹。索引或模型变化后使用新键，旧键通过TTL释放。显式查询范围不会借缓存越过公司或年度边界。

## 配置与检查

本机.env已设置以下值，保留已有模型密钥：

```dotenv
RAG_MEMORY_BACKEND=redis
RAG_REDIS_URL=redis://127.0.0.1:6379/0
RAG_MEMORY_TTL_SECONDS=0
RAG_RETRIEVAL_CACHE_ENABLED=true
RAG_REDIS_CACHE_URL=redis://127.0.0.1:6380/0
RAG_RETRIEVAL_CACHE_TTL_SECONDS=900
```

```powershell
docker compose -f compose.redis.yaml up -d --pull never --wait redis redis-cache
.\start-platform.ps1
# 结果文件受保护，复跑使用新文件名：
.\.venv\Scripts\python.exe scripts/check_redis_isolation.py --output reports/redis-isolation-new.json
.\.venv\Scripts\python.exe scripts/check_mcp.py --agent --memory-backend redis --output reports/mcp-redis-isolated-new.json
```

真实双Redis、BGE检索及111轮合成记忆验收21/21通过，覆盖清缓存、实际到期、实际LRU淘汰、缓存停机回退、两个服务重启、全部历史保留及最早事件召回。结果为reports/redis-isolation-verified.json，首次17项验收保留在redis-isolation-live.json。MCP→DeepSeek→CRAG→Redis跨进程追问11/11通过，结果为reports/mcp-crag-redis-isolated.json。234项单元测试、ruff、mypy通过；单元测试已隔离本机Redis配置。

这些结果验证存储与隔离行为，不等于新的金融答案准确率或高可用承诺。noeviction和AOF仍不能代替独立备份；达到内存上限会拒绝新写入，物理磁盘损坏或删除持久化卷仍会损失数据。不要用docker compose down -v清理长期记忆卷。

持久化与内存淘汰语义参见[Redis持久化文档](https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/)和[Redis淘汰策略](https://redis.io/docs/latest/develop/reference/eviction/)。
