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


async def check(agent):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "RAG_MEMORY_BACKEND": "layered",
           "RAG_ENABLE_AGENT_LOOP": str(agent).lower(), "RAG_ENABLE_LLM": str(agent).lower(), "RAG_AGENT_MODE": "crag" if agent else "strict"}
    server = StdioServerParameters(command=sys.executable, args=["-m", "invest_rag.interfaces.mcp_server"], cwd=str(ROOT), env=env)
    async with Client(server, read_timeout_seconds=300) as client:
        tools = await client.list_tools()
        capabilities = await client.call_tool("invest_capabilities", {})
        first = await client.call_tool("invest_ask", {"question": "贵州茅台2024年营业收入是多少？"})
        response = first.structured_content
        if first.is_error or not response:
            raise RuntimeError("MCP问答未返回结构化结果")
        followup = await client.call_tool("invest_ask", {"question": "它的研发投入呢？", "session_id": response["session_id"]})
        memory = await client.call_tool("invest_memory", {"session_id": response["session_id"]})
        second = followup.structured_content or {}
        checks = {"five_tools_discovered": len(tools.tools) == 5,
                  "answered_with_citations": response["status"] == "answered" and bool(response["citations"]),
                  "followup_subject_inherited": second.get("status") == "answered" and second["trace"]["memory"]["inherited"]["company"] == ["贵州茅台"],
                  "three_layers_present": set(memory.structured_content["stats"]["layers"]) == {"recent", "summary_chars", "episodic"}}
        if agent:
            checks["corrective_mode_reached"] = response["trace"].get("agent_mode") == "crag" and bool(response["trace"].get("corrective", {}).get("assessments"))
        return {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if all(checks.values()) else "failed",
                "scope": "真实官方SDK、stdio子进程、BGE与会话；Redis后端不在本检查中",
                "agent_enabled": agent, "checks": checks, "capabilities": capabilities.structured_content,
                "first": response, "followup": second, "memory": memory.structured_content}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", action="store_true", help="显式调用已配置真实模型及CRAG路径")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/mcp-stdio.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    result = anyio.run(check, args.agent)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"first", "followup"}}, ensure_ascii=False))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
