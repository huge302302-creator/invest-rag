import argparse
import json
import os
from dataclasses import replace

from invest_rag.core.config import Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore
from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.retrieval.rerank import resolve_reranker


def runtime_settings():
    return replace(Settings(),
        web_enabled=os.getenv("RAG_ENABLE_WEB", "false").lower() == "true",
        agent_enabled=os.getenv("RAG_ENABLE_AGENT_LOOP", "false").lower() == "true",
        agent_mode=os.getenv("RAG_AGENT_MODE", "strict"),
        agent_max_retrievals=int(os.getenv("RAG_AGENT_MAX_RETRIEVALS", "2")),
        agent_max_tokens=int(os.getenv("RAG_AGENT_MAX_TOKENS", "16384")),
        agent_max_seconds=float(os.getenv("RAG_AGENT_MAX_SECONDS", "120")),
        multi_max_tools=int(os.getenv("RAG_MULTI_MAX_TOOLS", "8")),
        multi_warn_tools=int(os.getenv("RAG_MULTI_WARN_TOOLS", "6")),
        multi_max_retrievals=int(os.getenv("RAG_MULTI_MAX_RETRIEVALS", "8")),
        multi_max_tokens=int(os.getenv("RAG_MULTI_MAX_TOKENS", "131072")),
        multi_max_seconds=float(os.getenv("RAG_MULTI_MAX_SECONDS", "240")))


def load_service(settings=None):
    settings = settings or runtime_settings()
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    return RAGService(IndexStore.load(settings, encoder), encoder, settings, resolve_reranker(settings))


def main():
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="投资助手 RAG")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="加载语料并构建 FAISS/BM25 索引")
    ingest = sub.add_parser("import", help="导入公开文档并显式标注元数据")
    ingest.add_argument("file")
    ingest.add_argument("--company", required=True)
    ingest.add_argument("--period", required=True)
    ingest.add_argument("--doc-type", default="年报")
    ingest.add_argument("--source-url", required=True)
    ingest.add_argument("--title")
    ask = sub.add_parser("ask", help="带引用问答")
    ask.add_argument("question")
    ask.add_argument("--company")
    ask.add_argument("--period")
    ask.add_argument("--strategy", choices=["hybrid", "dense", "bm25"], default="hybrid")
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--llm", action="store_true", help="显式启用 API 证据压缩，可能产生 API 费用")
    ask.add_argument("--web", action="store_true", help="固定规则检索巨潮年报全文，联网内容先过护栏")
    ask.add_argument("--agent", action="store_true", help="显式启用S4一次网页补检与LLM选摘，可能产生API费用")
    ask.add_argument("--agent-mode", choices=["strict", "multi"], default="strict", help="strict保留S4固定路径，multi由模型规划五种工具")
    fetch = sub.add_parser("fetch-announcements", help="限频获取巨潮年度报告并导入，随后显式build")
    fetch.add_argument("--company", required=True)
    fetch.add_argument("--period", required=True)
    serve = sub.add_parser("serve", help="启动本地界面与 REST API")
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        uvicorn.run("invest_rag.interfaces.api:app", host="127.0.0.1", port=args.port)
        return
    settings = runtime_settings()
    if args.command == "fetch-announcements":
        from invest_rag.data.cninfo import CNInfoSource
        from invest_rag.data.ingest import ingest_file

        source = CNInfoSource(settings.web_cache_dir)
        try:
            documents = source.reports(args.company, args.period)
            for document in documents:
                try:
                    target = ingest_file(document["path"], settings.corpus_dir, args.company, args.period,
                                         "年报", document["source_url"], document["title"],
                                         fetched_at=document["fetched_at"])
                    print(f"已导入：{target}")
                except ValueError as exc:
                    if "相同文档及元数据已存在" not in str(exc):
                        raise
                    print(str(exc))
            print(f"找到{len(documents)}份可用年报。导入后运行 invest-rag build，增量向量缓存会复用已有内容。")
        finally:
            source.client.close()
    elif args.command == "import":
        from pathlib import Path

        from invest_rag.data.ingest import ingest_file

        target = ingest_file(
            Path(args.file),
            settings.corpus_dir,
            args.company,
            args.period,
            args.doc_type,
            args.source_url,
            args.title,
        )
        print(f"已导入：{target}\n请运行 invest-rag build 更新索引。")
    elif args.command == "build":
        encoder = BGEEncoder(settings.model, settings.cache_dir)
        print(json.dumps(IndexStore.build(settings, encoder).manifest, ensure_ascii=False, indent=2))
    else:
        service = load_service(replace(settings, web_enabled=args.web and not args.agent, agent_enabled=args.agent, agent_mode=args.agent_mode,
            agent_max_retrievals=int(os.getenv("RAG_AGENT_MAX_RETRIEVALS", "2")),
            agent_max_tokens=int(os.getenv("RAG_AGENT_MAX_TOKENS", "16384")),
            agent_max_seconds=float(os.getenv("RAG_AGENT_MAX_SECONDS", "120"))))
        filters = {k: v for k, v in {"company": args.company, "period": args.period}.items() if v}
        try:
            answer = service.ask(args.question, filters, strategy=args.strategy, enable_llm=args.llm or args.agent)
            print(json.dumps(AnswerResponse.from_answer(answer).model_dump(), ensure_ascii=False, indent=2) if args.json else answer.answer)
        finally:
            service.close()


if __name__ == "__main__":
    main()
