# Planner工具缺参修复

故障根因是规划输出与工具schema不一致。原问题“贵州茅台的董事长是谁”未给报告年度；同题复现中，Planner仍输出web_search，但arguments只有search_query，没有必需的question、company、period。校验抛出ValidationError，旧的统一异常处理把它显示成tool_failure。实际尚未调用网页工具，因此不是Redis故障或网页请求失败。

当前修复覆盖multi与crag：

- Planner提示明确列出report_search/web_search的三个必填参数，search_query只是可选搜索词。
- 工具调用前，从原问题及会话解析出的唯一公司、唯一年度和原问题补全缺项。原始规划对象不被修改，补全记录为planning_arguments_completed。多公司、多年度不任意挑选；显式错误字段也不被偷偷替换。
- 无可用工具或缺少必要查询范围时明确要求补充公司/报告年度。年报工具不能根据历史报告确认现任人员，不猜当前年份。
- 对格式、类型、依赖或不可用工具错误，把字段级反馈交给Planner，只允许纠正一次。错误动作不执行，纠正仍消耗原模型/时间预算；没有第二次无限重试。
- 范围越界、注入、危险搜索词及未请求的行情/计算直接拒绝。工具仍受原参数白名单、作用域、依赖、单工具超时及引用校验约束。
- 参数两次仍不合格时返回planning_failed，gate_reason为planner_arguments_invalid，trace.planning_error包含错误类别和字段。与真正工具执行或网络失败分开记录。

人工可以先问“贵州茅台的董事长是谁”，得到年度澄清后再补充明确的报告年度。是否能给出姓名取决于对应报告证据，不能把“未再出现参数错误”当成“已经找到原文答案”。

自动验证包含原始web_search缺三字段载荷、唯一范围补全、无年度/多主体不猜测、类型纠正一次、连续两次失败、预算终止、越界和注入拒绝。真实BGE、DeepSeek、CRAG验证8/8通过，见reports/planner-arguments-live.json：首个错误动作由脚本明确注入，缺参补全后返回带原文来源的答案；错误类型经真实Planner纠正后回答，错误的第一次动作没有执行。web_search原始载荷只验证参数补全，不宣称发出了网页请求。脚本不改动用户会话。

复跑命令（会使用已配置真实模型；已有报告需更换输出名）：

```powershell
.\.venv\Scripts\python.exe scripts/check_planner_arguments.py --output reports/planner-arguments-new.json
```
