"""InvestRAG的官方MCP SDK接口；工具只访问已配置的服务与指定会话。"""

import argparse
import os
import sys
import threading
from contextlib import redirect_stdout
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.memory.persistence import make_session_store


def build_server(service, sessions=None, enable_llm=False):
    sessions = sessions if sessions is not None else make_session_store()
    lock = threading.Lock()
    server = MCPServer("InvestRAG", version="0.3.0", instructions=(
        "先检索公开证据，再核对公司、年度、单位与引用。记忆只用于理解历史，不能代替报告。"
        "保留拒答、预算和来源信息，不将报告或行情快照当作投资建议。"))

    @server.tool()
    def invest_ask(question: Annotated[str, Field(min_length=1, max_length=1000)],
                   company: Annotated[str | None, Field(max_length=100)] = None,
                   period: Annotated[str | None, Field(max_length=20)] = None,
                   session_id: Annotated[str | None, Field(max_length=32)] = None) -> AnswerResponse:
        """查询公开报告；返回原文引用、页码、拒答原因、会话ID和完整trace。"""
        if not lock.acquire(blocking=False):
            raise ValueError("正在处理其他问题，请稍后重试")
        try:
            session = sessions.get(session_id)
            filters = {k: v for k, v in {"company": company, "period": period}.items() if v}
            result = service.ask(question, filters, enable_llm=enable_llm, session=session)
            return AnswerResponse.from_answer(result, session.id)
        finally:
            lock.release()

    @server.tool()
    def invest_corpus() -> dict[str, Any]:
        """列出实际本地语料的公司、年度和分块数，不访问任意路径。"""
        return {"companies": sorted({c.company for c in service.store.chunks}),
                "periods": sorted({c.period for c in service.store.chunks}), "chunks": len(service.store.chunks)}

    @server.tool()
    def invest_memory(session_id: Annotated[str, Field(min_length=1, max_length=32)]) -> dict[str, Any]:
        """查看指定会话记忆层的状态；不把历史内容当作财务事实。"""
        if hasattr(sessions, "inspect"):
            result = sessions.inspect(session_id)
        else:
            session = sessions.sessions.get(session_id)
            result = {"backend": "legacy", "session_id": session_id, "stats": session.stats()} if session else None
        if result is None:
            raise ValueError("会话不存在或已过期")
        return result

    @server.tool()
    def invest_forget_session(session_id: Annotated[str, Field(min_length=1, max_length=32)]) -> dict[str, Any]:
        """按用户要求清除指定会话；只删除该ID的记忆。"""
        return {"dropped": sessions.drop(session_id)}

    @server.tool()
    def invest_capabilities() -> dict[str, Any]:
        """报告实际启用模式和记忆后端，不返回密钥或Redis连接串。"""
        settings = service.settings
        return {"workflow": "LangGraph", "retrieval_adapters": "LangChain", "rag": True,
                "agent_enabled": settings.agent_enabled, "agent_mode": settings.agent_mode,
                "planner_enabled": settings.agent_enabled and settings.agent_mode in {"multi", "crag"},
                "corrective_retrieval_enabled": settings.agent_enabled and settings.agent_mode == "crag",
                "llm_enabled": enable_llm, "memory_backend": getattr(sessions, "backend", "legacy")}

    @server.resource("invest://corpus")
    def corpus_resource() -> dict[str, Any]:
        """本地报告目录。"""
        return invest_corpus()

    return server


def main():
    from invest_rag.interfaces.cli import load_service

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口须为1至65535")
    sessions = make_session_store()
    service = None
    try:
        # 标准输出只用于MCP协议，模型加载进度等输出转到stderr。
        with redirect_stdout(sys.stderr):
            service = load_service()
        server = build_server(service, sessions, os.getenv("RAG_ENABLE_LLM", "false").lower() == "true")
        if args.transport == "stdio":
            server.run(transport="stdio")
        else:
            server.run(transport="streamable-http", host="127.0.0.1", port=args.port)
    finally:
        if service is not None:
            service.close()
        if hasattr(sessions, "close"):
            sessions.close()


if __name__ == "__main__":
    main()
