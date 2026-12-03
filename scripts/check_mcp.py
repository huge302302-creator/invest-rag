"""使用官方MCP Client通过真实stdio子进程调用InvestRAG；不模拟协议。"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from invest_rag.core.config import ROOT


async def followup_check(client, response):
    followup = await client.call_tool("invest_ask", {"question": "它的研发投入呢？", "session_id": response["session_id"]})
    memory = await client.call_tool("invest_memory", {"session_id": response["session_id"]})
    if followup.is_error or memory.is_error or not memory.structured_content:
        raise RuntimeError("MCP追问或记忆读取失败")
    return followup.structured_content or {}, memory.structured_content


async def check(agent, memory_backend="layered"):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "RAG_MEMORY_BACKEND": memory_backend,
           "RAG_ENABLE_AGENT_LOOP": str(agent).lower(), "RAG_ENABLE_LLM": str(agent).lower(), "RAG_AGENT_MODE": "crag" if agent else "strict"}
    server = StdioServerParameters(command=sys.executable, args=["-m", "invest_rag.interfaces.mcp_server"], cwd=str(ROOT), env=env)
    async with Client(server, read_timeout_seconds=300) as client:
        tools = await client.list_tools()
        capabilities = await client.call_tool("invest_capabilities", {})
        first = await client.call_tool("invest_ask", {"question": "贵州茅台2024年营业收入是多少？"})
        response = first.structured_content
        if first.is_error or not response:
            raise RuntimeError("MCP问答未返回结构化结果")
        if memory_backend == "layered":
            second, memory = await followup_check(client, response)
    restored = None
    if memory_backend == "redis":
        # 关闭第一台MCP服务后创建新的stdio子进程，追问不能依赖原进程内对象。
        async with Client(server, read_timeout_seconds=300) as client:
            try:
                snapshot = await client.call_tool("invest_memory", {"session_id": response["session_id"]})
                restored = snapshot.structured_content if not snapshot.is_error else None
                second, memory = await followup_check(client, response)
            finally:
                forgotten = await client.call_tool("invest_forget_session", {"session_id": response["session_id"]})
    checks = {"five_tools_discovered": len(tools.tools) == 5,
              "memory_backend_matches": memory["backend"] == memory_backend,
              "answered_with_citations": response["status"] == "answered" and bool(response["citations"]),
              "followup_subject_inherited": second.get("status") == "answered" and second["trace"]["memory"]["inherited"]["company"] == ["贵州茅台"],
              "three_layers_present": set(memory["stats"]["layers"]) == {"recent", "summary_chars", "episodic"}}
    if memory_backend == "redis":
        checks.update({"restored_after_server_restart": bool(restored and restored["stats"]["turns"] == 1),
                       "followup_recorded": memory["stats"]["turns"] == 2,
                       "retention_valid": memory["ttl_seconds"] > 0 or memory["ttl_seconds"] == -1,
                       "long_term_retained": memory["long_term"]["ttl_seconds"] == -1 and memory["long_term"]["turns"] == 2,
                       "test_session_deleted": not forgotten.is_error and bool((forgotten.structured_content or {}).get("dropped"))})
    if agent:
        checks["corrective_mode_reached"] = response["trace"].get("agent_mode") == "crag" and bool(response["trace"].get("corrective", {}).get("assessments"))
    return {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if all(checks.values()) else "failed",
            "scope": "真实官方SDK、stdio子进程、BGE与会话；" + (
                "Redis后端跨MCP服务进程恢复及追问" if memory_backend == "redis" else "Redis后端不在本检查中"),
            "memory_backend": memory_backend, "agent_enabled": agent, "checks": checks,
            "capabilities": capabilities.structured_content,
            "first": response, "followup": second, "memory": memory, "restored_memory": restored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", action="store_true", help="显式调用已配置真实模型及CRAG路径")
    parser.add_argument("--memory-backend", choices=["layered", "redis"], default="layered", help="Redis模式另验证MCP服务跨进程恢复")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/mcp-stdio.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    result = anyio.run(check, args.agent, args.memory_backend)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"first", "followup"}}, ensure_ascii=False))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
