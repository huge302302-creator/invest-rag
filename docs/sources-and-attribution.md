# 来源与改造说明

本项目依据用户提供的《投资助手 RAG 系统 · 项目计划书》实现。技术架构参考本机 `C:\research\Git-Hub\all-in-rag\code\C8` 和对应章节，保留数据准备、索引构建、检索优化、生成集成四个模块的组织方式；代码独立实现，未复制其源码。All-in-RAG 原仓库说明采用 CC BY-NC-SA 4.0，商业复用上游内容前应核对其当前许可。

金融语料来自巨潮资讯公开披露的发行人原始年报：

| 原始报告 | 披露日期 | 原始 PDF |
| --- | --- | --- |
| 贵州茅台 2023 年年度报告 | 2024-04-03 | [公开原文](https://static.cninfo.com.cn/finalpage/2024-04-03/1219506510.PDF) |
| 贵州茅台 2024 年年度报告 | 2025-04-03 | [公开原文](https://static.cninfo.com.cn/finalpage/2025-04-03/1222993920.PDF) |
| 比亚迪 2024 年年度报告全文 | 2025-03-25 | [公开原文](https://static.cninfo.com.cn/finalpage/2025-03-25/1222881496.PDF) |

`data/corpus` 中的材料是 30 个页级原文摘录，不是自行编造的财务案例。来源文件版权归其权利人所有；本项目用于本地检索学习及出处核对，未使用商业研报库。提取时仅清理页眉、页码和多余空行，没有改写数值。原始文件 SHA-256 存在 `data/sources.json`，摘录与原报告之间的对应关系存在 `data/corpus_manifest.json`。

报告期与披露日期是两类字段：例如 2024 年报告在 2025 年披露。本版按报告期过滤，没有实现按信息披露时点回测；不能据此宣称“无未来信息泄露的量化回测系统”。所有材料是固定历史快照。

评测问题、参考答案、工程代码和 UI 在本次项目中编写。30 条问题是开发自建集，未经过第三方或用户人工盲审；人工判分表保留为空。没有把外部大模型当作已经完成的评委。
# CFQA外部评测来源

CFQA测试题来源于[ygan/CFQA固定提交](https://github.com/ygan/CFQA/tree/61c9ec3c4335d0411a1735cd228af8b3ead114fc)，原许可为MIT，Copyright (c) 2025 ygan。许可和原始测试划分保存在data/external/cfqa，选取记录保留上游ID、题干、参考答案和页码。

外部评测使用[海天味业2022年年度报告](https://static.cninfo.com.cn/finalpage/2023-04-26/1216595423.PDF)，PDF全文191页，源文件SHA-256为b23d6decaa7ea3007ce920927c3bbc0c07246f2832abe49e221a715b97cc03c9。该报告用于独立评测索引，其来源与抽样协议见data/benchmarks/cfqa/manifest.json。

S3公告搜索请求参数以[巨潮官网全文搜索前端源码](https://static.cninfo.com.cn/new/js/app/disclosure/fulltextsearch/search_new.js)为依据。实际命中[贵州茅台2022年年度报告](https://static.cninfo.com.cn/finalpage/2023-03-31/1216281757.PDF)与[比亚迪2022年年度报告](https://static.cninfo.com.cn/finalpage/2023-03-29/1216246589.PDF)。抓取时间、文件校验值与逐题引用见reports/e10_web.json和data/online本地快照；全文未加入Git，版权归原权利人。

S5行情来自[腾讯财经贵州茅台页面](https://gu.qq.com/sh600519/gp)所使用的qt.gtimg.cn接口。字段位置参照该页面的[前端适配代码](https://st.gtimg.com/quotes/hs-fund/bundle.13362df9.js)与[时刻处理代码](https://wzq.gtimg.com/resources/web-quota-page/SuperData_v20260825.js)。解析公司、证券代码、价格和提供方时刻，结果标为quote/非报告快照，保留原响应摘要与UTC抓取时间。
