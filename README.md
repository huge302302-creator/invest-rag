# 知衡 · 投资信息 RAG 助手

[GitHub Agent + RAG 项目对标、实测问题与下一版验收标准](docs/agent-rag-comparison.md)

根据《投资助手 RAG 系统 · 项目计划书 v1.0》实现的本地项目。支持中文财报检索、公司/报告期/文档类型过滤、原文证据问答、页码引用、低相关性拒答，以及 E1–E5 对比实验。

当前语料为 **3 份真实公开年报、30 个页级 Markdown 摘录**：贵州茅台 2023 年报、贵州茅台 2024 年报、比亚迪 2024 年报。它们不是 30 份独立报告，也不是实时金融数据。

## 立即运行

本机项目位于 `C:\forwork\ai\invest-rag`，已创建独立 Python 3.12 虚拟环境及索引。

双击 `start.cmd`，或在 PowerShell 执行：

```powershell
cd C:\forwork\ai\invest-rag
.\start.ps1
```

浏览器打开 <http://127.0.0.1:8765>。首次载入 BGE 模型需要数秒。关闭服务按 Ctrl+C。若端口已被本项目占用，可直接打开上述地址。

默认 **本地证据摘录模式**，不需要 API key，不会读取其他项目的 OpenAI key 或调用付费模型。它返回报告原文，保留财务数字和口径；复杂推理和自由撰写研究结论不在此模式中。

可直接尝试：

- 贵州茅台2024年的营业收入是多少？
- 比亚迪2024年的研发投入是多少？
- 对比贵州茅台2023年和2024年的基本每股收益。
- 华为2024年的营业收入是多少？（未入库主体，拒答）
- 比亚迪明天股价会涨吗？（超出项目范围，拒答）

## 命令行与 API

```powershell
.\.venv\Scripts\invest-rag.exe ask "贵州茅台2024年营业收入是多少？"
.\.venv\Scripts\invest-rag.exe ask "研发投入是多少？" --company 比亚迪 --period 2024 --json
.\.venv\Scripts\invest-rag.exe ask "比亚迪2024年基本每股收益" --strategy dense
```

API 文档：<http://127.0.0.1:8765/docs>。

```powershell
$query = @{ question = '贵州茅台2024年的营业收入是多少？'; strategy = 'hybrid' } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8765/api/ask -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($query))
```

返回字段包括 `status`、`answer`、`sources`、`trace`。`sources` 提供来源 URL、PDF 页码、公司、报告期、原文与字符偏移；`trace` 提供生效的过滤条件、稠密相似度、BM25 分数和门控结果。

## 换机安装与复现

需要 `uv`；不需要 Docker、Node、Poppler 或数据库。依赖版本固定在 `uv.lock`。

```powershell
uv sync --locked --extra dev --index-url https://pypi.tuna.tsinghua.edu.cn/simple
$env:PYTHONUTF8 = '1'
# 仓库自带已整理的 Markdown，可直接建索引。
.\.venv\Scripts\invest-rag.exe build
.\start.ps1
```

本机会自动发现教程目录中的 `bge-small-zh-v1.5`；换机后使用 `BAAI/bge-small-zh-v1.5` 下载，或设置 `RAG_EMBEDDING_MODEL` 为本地完整模型目录。国内下载受限时可自行设置 `HF_ENDPOINT`。模型下载失败会明确报错，不会悄悄换成假向量。首次模型下载约 100 MB，PyTorch 等依赖另计。

原始 PDF 已下载在本机 `data/raw`，默认不纳入 Git。重建来源与摘录：

```powershell
.\.venv\Scripts\python.exe scripts/fetch_sources.py
.\.venv\Scripts\python.exe scripts/prepare_corpus.py
.\.venv\Scripts\invest-rag.exe build
```

来源 URL、披露日期和文件 SHA-256 见 `data/sources.json`；摘录选页及出处见 `data/corpus_manifest.json`。引用的页码是 PDF 物理页码，从 1 开始。

## 导入你自己的公开文档

支持 UTF-8 Markdown、TXT 和数字原生 PDF；PDF 不做 OCR，扫描件会明确报错。导入后重建索引：

```powershell
.\.venv\Scripts\invest-rag.exe import 'C:\资料\公司年报.pdf' --company '某公司' --period 2024 --doc-type 年报 --source-url 'https://example.com/原始报告.pdf'
.\.venv\Scripts\invest-rag.exe build
```

也可以直接把有 YAML 元数据的 Markdown 放入 `data/corpus`，参考已有文件。必填字段：`doc_id`、`title`、`company`、`period`、`doc_type`、`source_url`。PDF/TXT 可以使用同名 `.pdf.json` / `.txt.json` 元数据文件。未知元数据、重复文档 ID、模型不一致和语料变更都会报错。批量导入后统一 build，再重启服务。

## 可选大模型

复制 `.env.example` 为 `.env`，设置：

```dotenv
RAG_ENABLE_LLM=true
RAG_LLM_API_KEY=你自己的密钥
RAG_LLM_BASE_URL=https://api.moonshot.cn/v1
RAG_LLM_MODEL=你账户实际可用的模型名
```

重启服务后生效；命令行通过 `--llm` 显式启用。接口兼容 OpenAI Chat Completions，可配置 Moonshot 等端点。不会假设注册赠送额度或替你充值。

模型负责挑选和压缩原文证据，所有引文都要通过“引用编号有效 + 引文是连续原文子串”的检查；API 故障、额度不足或引文不合格时回退本地摘录。**没有实际调用付费 API 验证在线兼容性**，但本地引用校验与错误回退路径有测试。

## 验证和实验

```powershell
.\verify.ps1
# 或分别执行
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/evaluate.py --experiments
```

已有结果保存在 `reports/evaluation.json`、`reports/experiments.json`、`reports/answers.json`，阅读版见 [评测报告](docs/evaluation.md)。30 条问题覆盖事实问答、显式过滤和多文档对比；另有门控开发集与拒答回归集。

自动指标衡量检索与证据覆盖，**不等于生成答案正确率，也不是独立盲测**。逐题答案人工评审表为 `reports/manual_review.csv`，判分列保持空白，避免伪造人工评测。阈值迁移到更多公司和更大语料后应重新校准。

## 工程结构

```text
src/invest_rag/
  documents.py   元数据、Markdown/PDF 解析、结构分块、父文档上下文
  embeddings.py  BGE CPU 编码、模型指纹、嵌入缓存
  index.py       FAISS + JSON/NPY、校验与版本指针
  retrieval.py   预过滤、BM25/jieba、向量召回、RRF/加权、MMR/去重
  generation.py  相关性门控、范围拒答、证据摘录、可选 LLM 引文压缩
  service.py     检索到回答的统一流程
  ingest.py      元数据明确的本地文档导入
  api.py/cli.py  FastAPI 和命令行入口
web/             中文响应式本地界面
data/            语料、来源清单和评测集
scripts/         下载、摘录准备、评测与界面检查
tests/           来源隔离、索引一致性、拒答、引用及 API 测试
docs/            架构、评测和面试说明
reports/         真实运行结果与截图
```

## 实现范围

本项目实现计划书的单机 RAG 阶段。没有接入实时行情、交易、多智能体辩论、用户账户、OCR 或企业部署。默认仅监听本机 `127.0.0.1`。它可作为之后 FinAgent 的文档和检索模块基础。

架构参考本机 All-in-RAG C8 的四模块思路，业务代码独立实现，没有复制上游源码。参考和许可说明见 [来源说明](docs/sources-and-attribution.md)；架构细节见 [架构文档](docs/architecture.md)。
