"""以可终止工作进程执行S4，外层墙钟期限覆盖模型载入、CPU推理与网络调用。"""

import json
import multiprocessing
import os
import time
from dataclasses import replace
from typing import cast

from invest_rag.core.budget import RequestBudget
from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer
from invest_rag.observability.trace import Trace


def agent_worker(connection, settings):
    from invest_rag.core.agent import AgentState, AgentWorkflow
    from invest_rag.interfaces.cli import load_service

    service = None
    try:
        service = load_service(replace(settings, agent_enabled=False, web_enabled=True))
        service.settings = settings
        workflow = AgentWorkflow(service)
        while True:
            request = connection.recv()
            if request is None:
                break
            trace = Trace(request["trace_id"])
            trace.set(retrieval_strategy=request["strategy"], fusion=request["fusion"],
                      diversify=request["diversify"], gate=True)
            if request["memory"]:
                trace.set(memory=request["memory"])
            initial = cast(AgentState, {k: request[k] for k in ["question", "filters", "strategy", "fusion", "diversify", "conversation"]})
            initial.update({"trace": trace, "enable_llm": True, "use_gate": True, "result": None,
                            "web_tries": 0, "model_events": [],
                            "route": service.router.route(request["question"], request["filters"]),
                            "budget": RequestBudget(settings, started=request["started"])})
            result = workflow.graph.invoke(initial, config={"recursion_limit": 32})["result"]
            connection.send(result)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send({"worker_error": type(exc).__name__})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        if service is not None:
            service.close()
        connection.close()


class IsolatedAgentRunner:
    def __init__(self, service, worker_target=None):
        self.service = service
        self.worker_target = worker_target or agent_worker
        self.process = None
        self.connection = None

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=.5)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout=.5)
            else:
                self.process.join(timeout=0)
            self.process.close()
            self.process = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def ask(self, question, filters, strategy, fusion, diversify, enable_llm, memory, conversation):
        settings = self.service.settings
        started = time.monotonic()
        trace = Trace()
        route = self.service.router.route(question, filters)
        trace.set(route=route.to_dict(), strategy=route.strategy, gate=True)
        if memory:
            trace.set(memory=memory)

        def refusal(status, reason, detail):
            trace.set(strategy="REFUSE", gate_reason=status, agent={"error": detail, "budget": {
                "max_seconds": settings.agent_max_seconds, "max_tokens": settings.agent_max_tokens,
                "actual_tokens": None, "worker_usage_known": False}})
            trace.step("refused", status=status)
            return Answer(question, f"{reason}\n\n{DISCLAIMER}", status, "refusal", reason, trace=trace.to_dict())

        if route.strategy in {"REFUSE", "DIRECT"}:
            # 护栏和术语表不需要启动模型或工作进程。
            return self.service.workflow.graph.invoke({"question": question, "filters": filters,
                "strategy": strategy, "fusion": fusion, "diversify": diversify, "use_gate": True,
                "enable_llm": False, "conversation": conversation, "trace": trace, "result": None})["result"]
        if not enable_llm or not os.getenv("RAG_LLM_API_KEY") or not os.getenv("RAG_LLM_MODEL"):
            return refusal("configuration_required", "Agent模式需要显式启用并配置模型接口。", "llm_not_configured_or_enabled")
        if len(json.dumps([question, filters, conversation, memory], ensure_ascii=False).encode("utf-8")) > 16_000:
            return refusal("budget_exceeded", "问题与会话内容超过本次输入预算。", "input_size")
        reused = self.process is not None and self.process.is_alive()
        if not reused:
            self.close()
            context = multiprocessing.get_context("spawn")
            self.connection, child = context.Pipe()
            self.process = context.Process(target=self.worker_target, args=(child, settings), daemon=True)
            self.process.start()
            child.close()
        connection = self.connection
        assert connection is not None
        try:
            connection.send({"question": question, "filters": filters, "strategy": strategy, "fusion": fusion,
                "diversify": diversify, "conversation": conversation, "memory": memory,
                "started": started, "trace_id": trace.id})
            remaining = settings.agent_max_seconds - (time.monotonic() - started)
            if remaining <= 0 or not connection.poll(remaining):
                self.close()
                return refusal("budget_exceeded", "本次任务已达到时间预算上限，工作进程已终止。", "wall_time")
            result = connection.recv()
            if not isinstance(result, Answer):
                self.close()
                return refusal("tool_failure", "工作进程未返回有效证据结果。", "worker_failure")
            if time.monotonic() - started >= settings.agent_max_seconds:
                self.close()
                return refusal("budget_exceeded", "本次任务已达到时间预算上限，结果已停止返回。", "wall_time")
            result.trace["agent_runtime"] = {"wall_ms": round((time.monotonic() - started) * 1000, 1), "worker_reused": reused}
            return result
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            return refusal("tool_failure", "工作进程调用失败，未生成缺少证据的回答。", "worker_disconnected")
