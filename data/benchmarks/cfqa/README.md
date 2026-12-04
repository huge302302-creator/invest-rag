# CFQA公开外部评测

来源为[ygan/CFQA](https://github.com/ygan/CFQA/tree/61c9ec3c4335d0411a1735cd228af8b3ead114fc)，固定提交为61c9ec3c4335d0411a1735cd228af8b3ead114fc。许可文件和原始测试划分保存在data/external/cfqa，manifest.json记录各文件SHA-256。

本版本使用split_by_year_test.json的2084条公开测试记录。脚本依据上游元数据选取2022单年度、有参考页的题目，按可用题数最多与股票代码排序确定海天味业，再以固定ID哈希抽取15题。另按同一哈希从15家其他公司各取1题，其对应报告扣留，作为当前评测索引的不可答题。问题、参考答案和上游ID逐字保留，公司及年份作为显式过滤参数。

正例索引包含[海天味业2022年报全文191页](https://static.cninfo.com.cn/finalpage/2023-04-26/1216595423.PDF)，所有页面按现有500/100分块方式导入，参考页用于计分。PDF与生成索引缓存保存在本机，下载地址和摘要在manifest.json。运行prepare_cfqa.py可以重建。

这是公开外部留出评测，抽样者已查看来源样例。记录首次输出后冻结结果，门控阈值保持S1配置。正例仅覆盖一家公司的一个年份，负例均为缺少公司报告，因此结果只衡量该范围内的取证和拒答行为。上游答案与页码保留人工复核入口，状态正确率和参考页命中率分别计量，答案正确率保持待审。

复现时从项目根目录执行以下命令。

```powershell
.\.venv\Scripts\python.exe scripts/prepare_cfqa.py
.\.venv\Scripts\python.exe scripts/evaluate_blind.py --dataset data/benchmarks/cfqa/questions.jsonl --author "CFQA ygan public year-held-out test" --external-manifest data/benchmarks/cfqa/manifest.json
```

已有完成记录会受到覆盖保护，后续复跑使用新的--output路径保留首轮。全文主服务使用 data/report_archive 与 data/index；CFQA 使用 data/benchmarks/cfqa 下的独立语料和索引，各自记录语料指纹。CFQA 复测使用本地摘录与关闭精排的配置。

保留冻结题集并迁移旧版评测索引时，从项目根目录执行下列命令。第一条只在外部语料指纹与冻结清单一致时切换评测索引版本。第二条在装有 Ragas 0.4.4 的评测环境中，使用项目配置的模型对全部 15 道可答题与上游参考答案逐题打分；对缺报告的 15 道题单独统计拒答。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_blind.py --dataset data/benchmarks/cfqa/questions.jsonl --author ygan/CFQA --external-manifest data/benchmarks/cfqa/manifest.json --rebuild-index --output tmp/cfqa-replay.json
.\tmp\framework-eval\Scripts\python.exe scripts/score_cfqa.py --input tmp/cfqa-replay.json --output tmp/cfqa-semantic.json
```

复测得到 15/15 道可答题命中上游参考页，15/15 道缺报告题拒答。语义评分均值为 0.967，逐项人工判分仍待完成。[本地摘录输出](../../../reports/review-current-cfqa.json) · [逐题语义评分](../../../reports/review-current-cfqa-semantic.json)
