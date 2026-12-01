# 固定规则联网数据

S3以db93c4d为本地基线，新增巨潮官网公告标题搜索和PDF全文获取。用户须指定明确公司与年度，一次最多四组主体，固定检索年报，不调用LLM、不进行检索反馈重试。

## 使用

```powershell
# 单次问答显式联网，不修改默认模式
.\.venv\Scripts\invest-rag.exe ask '贵州茅台2022年营业收入是多少？' --company 贵州茅台 --period 2022 --web --json

# 获取公告并导入生产语料，随后单独建索引；重复导入同一文件会提示已存在
.\.venv\Scripts\invest-rag.exe fetch-announcements --company 贵州茅台 --period 2022
.\.venv\Scripts\invest-rag.exe build
```

服务端通过项目.env设置RAG_ENABLE_WEB=true后重启，/api/health中的web.enabled显示实际状态。当前.env未启用此功能。默认生产语料仍为原3份报告、30个页级摘录。

工具的搜索范围是巨潮公开年度报告，不是通用互联网搜索。股票行情、季报和无明确主体的宽泛搜索尚不支持。只接收完整年报标题，半年度报告、摘要、业绩说明会与更正公告均排除；修订版全文可以并列返回。

## 数据路径与护栏

1. HTTPS主机白名单限定www.cninfo.com.cn与static.cninfo.com.cn。每次跳转重新检查，不接受用户传入的任意URL。
2. 每个源站先读取robots.txt，404/410作为无已发布规则，401/403、5xx及异常停止访问。按每主机至少1秒间隔发送请求，并遵守更长的Crawl-delay或Request-rate。
3. 响应在解压后按字节限额读取，附件最大20MB。保存搜索JSON、请求状态和SHA-256、附件、snapshot.json。抓取时间采用UTC带时区时间。
4. 搜索标题与摘要先扫描，PDF全文再次扫描。命中指令时整份丢弃，扫描发生在嵌入、排序与生成之前；原有生成侧逐字引用校验仍保留。
5. 外部候选走BGE、BM25、RRF及MMR。网页双阈值为0.53/0.50，比报告默认阈值均增加0.05；开发用use_gate=False也不能绕过网页门控。
6. 本地来源和外部来源保留各自候选。回答并列展示原文、口径与来源时间，不让模型自动判断哪个数字正确。

Citation增加兼容默认字段source_type与fetched_at。已入库材料为report，临时联网材料为web，即使其附件本身是年报也标明来自本次网页检索。quote预留给后续行情工具。旧材料时间未知时明确返回null，旧Chunk默认字段不写入指纹，已有索引仍可加载。

## 快照与复现

默认运行优先回放已有快照，不自动刷新历史抓取时间。查询、附件和校验值位于data/online，PDF与缓存不纳入Git。复跑使用同一目录；需要新观察时显式选择新cache-dir。

```powershell
# 首次联网获取缺失快照，之后默认离线回放
.\.venv\Scripts\python.exe scripts/evaluate_web.py --live
.\.venv\Scripts\python.exe scripts/evaluate_web.py
.\.venv\Scripts\python.exe scripts/check_web_regressions.py
```

本机E10共6题。4条本地缺报告正例从0/4变为2/4回答，两条命中茅台2022与比亚迪2022年报；五粮液2022、宁德时代2023的搜索未返回可用结果，仍拒答。两条无证据负例均拒答，10条离线网页注入样例全部隔离。来源URL、时间和引文保存在reports/e10_web.json，答案语义正确率仍需人工核验。

E5原有“不可答”标签针对固定的本地语料。S3不退化验收保持该语料及默认关闭联网的条件，E1–E6、E8–E9和完整回答均与S2相等。新增来源改变了“缺报告”题的证据条件，单列E10覆盖率，不混算旧E5分母。当前两条E10负例不能证明任意同报告内的无答案题都能拒答。

另用真实茅台2022全文验证ingest→build→load→再次build，得到421个分块，时间保留且指纹相同。只在tmp/s3-ingest中执行，未扩充生产语料，明细见reports/s3-ingest.json。嵌入缓存按原模型签名与正文复用，build仍重建FAISS文件，未实现在线原地追加向量。

本阶段最大的意外是公告搜索会返回半年度报告和年报说明会。已加入完整标题规则与测试；还发现压缩响应在重建httpx.Response时会二次解压，现已移除解码后的编码头，并用压缩内容及解压后大小上限测试验证。首轮失败记录保存在reports/e10_first_attempt.json。

## 后续前置条件

S4还需实际模型来改写搜索词和选择证据，并验证一次反馈检索、token/耗时预算及E11。当前项目没有配置RAG_LLM_API_KEY和RAG_LLM_MODEL，未运行真实模型验收，不能宣称已经完成Agent反馈环。S5依赖连续三次E11验收，当前不进入。
