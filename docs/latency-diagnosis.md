# 两次人工问答耗时诊断

原问题为“贵州茅台的董事长是谁”和“贵州茅台2024年的营业收入是多少？”。原第一问状态为tool_failure；复现时Planner选择web_search，却只传search_query，缺少年报工具要求的question/company/period。规划参数校验失败，未实际完成检索。原始失败完整trace没有落盘，具体参数错误由同题复现确认，记录见reports/latency-diagnosis-9a1ef700.json。

原第二问页面记录2.9596秒，其中规划882.3ms，检索与CRAG评价合计1032ms，选摘562.9ms，反思478.4ms。串行调用模型4次；检索缓存不会跳过评价、选摘或反思。相同问题第一次复现为2.459秒，后续实测为7.3898秒，其中单次规划调用4942.7ms，其余三次调用分别652.9、851.5、822.0ms。没有以一次前后差异宣称稳定提速，也不能仅从总请求时间区分网络连接、提供方等待和生成时间。

已实现：

- 对缺少报告年度的董事长、总经理、法定代表人提问，在模型规划前明确要求报告年度，避免参数错误；不根据历史报告声称现任人员。
- Web/API启动时预热并复用Agent工作进程和本地BGE，不调用付费模型。本机本次工作进程预热13219ms，服务完成预热后才宣告启动完成。可通过RAG_AGENT_WARMUP=false关闭预热，关闭后首问承担加载成本。
- Agent总耗时包含冷启动、加载及IPC；原图内步骤累计另保留workflow_ms。API返回handler总耗时和memory_load_ms，避免界面只展示图内执行时间。
- 每次模型调用记录latency_ms和失败类型。Web stderr日志写入request_timing JSON，包含trace_id、状态、分步耗时和模型阶段时间，不写问题、原文、密钥或模型输出。

修复后同题检查6/6通过：缺年度提问HTTP总耗时58.1ms，0次模型调用；营收问题仍执行4次模型调用并返回有引用答案，HTTP总耗时7389.8ms，记忆加载14.4ms。原有Redis会话未修改，测试使用独立会话并定向清理。报告为reports/latency-diagnosis-verified.json，239项测试、ruff和mypy通过。

当前本机日志：tmp/platform-timed.stdout.log、tmp/platform-timed.stderr.log。前台启动时同样输出到启动终端。原服务日志tmp/platform-isolated.*.log仍保留。上述均为开发环境观测；尚未统计多次请求的稳定p50/p95，未新增答案缓存、未关闭CRAG反思。
