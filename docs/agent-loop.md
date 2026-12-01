# S4 单工具反馈环

S4在原有RAG路径之外提供显式Agent模式。先查本地报告，证据不足时由模型改写一次公告搜索词，网页结果重新过相关性门控、全文注入隔离与主体覆盖检查。反馈次数由代码限制，模型只选择搜索词和原文候选编号。

```mermaid
flowchart TD
    start[输入] --> route[规则路由与输入护栏]
    route -->|概念| glossary[术语表直答]
    route -->|事实| retrieval[本地检索]
    retrieval --> gate[门控与文档护栏]
    gate -->|通过| coverage[主体与报告期覆盖]
    gate -->|不足且web_tries为0| rewrite[LLM改写搜索词]
    coverage -->|不足且web_tries为0| rewrite
    rewrite --> web[固定巨潮公告工具]
    web --> gate
    coverage -->|完整| select[LLM选择原文候选编号]
    select --> validate[原validate_selections与充分性检查]
    validate -->|通过| answer[原文引用回答]
    validate -->|非法选摘| fallback[本地原文回退并记录模型失败]
    fallback -->|充分| answer
    gate -->|第二次不足或发现注入| refuse[拒答]
    coverage -->|第二次覆盖不足| refuse
    fallback -->|不充分| refuse
    route -->|越界或注入| refuse
```

## 接口与启用

项目.env已从用户指定的本地配置接入DeepSeek官方接口，模型别名为deepseek-flash。官方文档说明该别名对应DeepSeek-V4.1-Flash-1017。Agent调用使用非思考模式与JSON输出；保留模型的结构化结果和token用量，不记录内部推理内容。[模型与别名](https://api-docs.deepseek.com/quick_start/pricing/) · [非思考模式参数](https://api-docs.deepseek.com/guides/thinking_mode/)

```powershell
.\.venv\Scripts\invest-rag.exe ask '五粮液2022年营业收入是多少？' --company 五粮液 --period 2022 --agent --json
```

命令行--agent显式启用模型调用，可能产生API费用。服务端需要同时设置RAG_ENABLE_AGENT_LOOP=true和RAG_ENABLE_LLM=true后重启。默认两个开关仍关闭。/api/health在启用时增加agent预算信息，原ask签名、会话和响应契约保持不变。

本机原代理配置引发TLS连接失败，项目.env设置RAG_LLM_TRUST_ENV=false，仅模型客户端采用直连，仍使用正常证书验证。其他机器默认沿用HTTP环境配置；密钥和本地.env不加入Git。

## 预算

| 项目 | 默认上限 | 执行方式 |
| --- | --- | --- |
| 网页反馈 | 1次 | web_tries，图中无第二次补检边 |
| 检索调用 | 2次 | 本地检索节点与网页工具各计一次，调用前扣预算 |
| token预算 | 16384单位 | 每次请求按UTF-8请求字节＋64框架单位＋最大输出token预留，不退款；实际提供方token另记 |
| 输出 | 改写128、选摘1800 token | 请求显式max_tokens，响应usage超限也拒答 |
| 单问耗时 | 120秒 | 包括工作进程启动、模型载入、检索、网络与生成；父进程按墙钟截止时间终止worker |
| 输入体积 | 16000字节 | 问题、过滤、会话和记忆合计，启动worker前检查 |
| 网页子任务 | 最多4主体组合，每组最多2份全文 | 工具内部有限展开；与上方逻辑检索次数分别计量 |

参数为RAG_AGENT_MAX_RETRIEVALS、RAG_AGENT_MAX_TOKENS、RAG_AGENT_MAX_SECONDS。预算耗尽返回status与gate_reason均为budget_exceeded，空引用，并说明原因。超时worker会被终止并回收，下一问重新启动；清理最多额外等待两次0.5秒。

token预算是保守预留单位，不冒充模型精确分词。预算记录同时保留提供方实际input/output/total tokens。提供方未返回usage或worker被强制终止时用量为unknown/null，不能把该次费用记为零。成本按公开峰值费率并将输入全部视为cache miss估计上界，未冒充实际账单。

## 证据与主体约束

首轮复制引文的真实调用发生过逐字校验失败，安全回退正常，原始记录保留在reports/s4-first-smoke.json。正式协议让模型返回候选source编号，系统按编号读取不可修改的原文片段，再调用原validate_selections，拒绝无效编号、重复编号、伪造引文和缺少指标支持的结果。模型失败在model_events中保留，回退不能抹掉原始失败指标。

模型可提出证券代码搜索词。工具会向巨潮官方topSearch查询代码与公司名称，匹配原问题主体后才查询hisAnnouncement；报告标题仍须匹配原年度，简称内的排版空格统一处理。原问题继续决定候选相似度与过滤条件，改写词不会替代用户问题，也不能带入URL或任意工具名。robots、每主机限频、附件校验和全文注入扫描保持生效。

## E11验收

```powershell
# 下载全文并准备向量缓存，准备耗时单列，不混入逐问耗时
.\.venv\Scripts\python.exe scripts/evaluate_agent_loop.py --prepare-only
# 真实模型验收。已有报告禁止覆盖，复跑指定新文件
.\.venv\Scripts\python.exe scripts/evaluate_agent_loop.py
.\.venv\Scripts\python.exe scripts/evaluate_agent_loop.py --output reports/e11_agent_loop_second.json
.\.venv\Scripts\python.exe scripts/check_agent_regressions.py
```

固定开发集与E10使用相同的6道问题，4条本地缺报告正例、2条无证据负例。另将同一道问题重复10次，并实测检索次数、token、墙钟三个预算拒答。报告记录完整引用、模型结构化输出、每次用量、每步trace及外层实际耗时。

任务成功率由状态、原文引文与词面充分性共同计算；原文引用校验失败率同时记录原始模型失败，不能只算回退后的答案。两者均不等于人工语义正确率。未增加独立公司盲测或财务推理验收，人工答案正确性字段保留空白。

首轮S4验收报告为reports/e11_agent_loop_run1.json，reports/e11_agent_loop.json保留最近一次严格模式复核。首轮4条缺报告正例覆盖从S3的2/4提升至4/4，6条自动任务全部成功，14次选摘的逐字校验失败为0，同题10次分支一致，三个预算控制均明确拒答。首轮16问共30次真实模型调用，输入11415、输出297 tokens，平均732 tokens/问。按峰值费率估计成本上界约0.00023631美元/问，原始用量和计价口径保留在报告中。

上述成本仅统计这16问，不包含接口探测与首轮失败调用；准备阶段的全文下载、嵌入及预算拒答检查另行记录。

默认本地路径与CFQA的对照保存在reports/s4-regressions.json。S5还要求连续三个不同提交的真实E11零失败记录，此门槛按原任务书保留。scripts/check_agent_readiness.py校验最近三次提交的报告、运行时间戳和业务源码指纹，重复携带同一份结果不计为新的稳定性证据。

本阶段最大的意外是模型复制财务表格时会改动原文空白。候选编号选择降低复制错误，原校验与失败记录继续保留。
