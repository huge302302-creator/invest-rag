"""以可终止工作进程执行S4，外层墙钟期限覆盖模型载入、CPU推理与网络调用。"""

import json
import multiprocessing
import os
import threading
import time
from dataclasses import replace
from functools import wraps
from typing import Any, cast

from invest_rag.core.budget import RequestBudget
from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer
from invest_rag.observability.trace import Trace


def exclusive(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


def agent_worker(connection, settings):
    from invest_rag.core.agent import AgentState
    from invest_rag.core.execution import make_agent_workflow
    from invest_rag.interfaces.cli import load_service

    service = None
    workflow: Any = None
    try:
        service = load_service(replace(settings, agent_enabled=False, web_enabled=True))
        service.settings = settings
        service.tool_notify = lambda event: connection.send({"tool_event": event})
        workflow = make_agent_workflow(service)
        connection.send({"worker_ready": True})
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
            result = workflow.graph.invoke(initial, config={"recursion_limit": 64})["result"]
            from invest_rag.generation.narrative import organize_answer

            if "presentation" not in result.trace:
                composition_started = time.perf_counter()
                result = organize_answer(result, initial["budget"])
                if "presentation" in result.trace:
                    composition_ms = round((time.perf_counter() - composition_started) * 1000, 1)
                    result.trace["steps"].append({"step": "answer_composition", "ms": composition_ms,
                                                 "status": result.trace["presentation"]["status"]})
                    result.trace["latency_ms"] += composition_ms
                    result.trace["agent"]["budget"] = initial["budget"].to_dict()
            connection.send(result)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send({"worker_error": type(exc).__name__})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        if workflow is not None and hasattr(workflow, "close"):
            workflow.close()
        if service is not None:
            service.close()
        connection.close()


class IsolatedAgentRunner:
    def __init__(self, service, worker_target=None):
        self.service = service
        self.settings = service.settings.agent_profile()
        self.worker_target = worker_target or agent_worker
        self.process = None
        self.connection = None
        self.ready = False
        self._lock = threading.RLock()

    @exclusive
    def close(self):
        self.ready = False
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

    @exclusive
    def start(self):
        if self.process is not None and self.process.is_alive():
            return True
        self.close()
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=self.worker_target, args=(child, self.settings), daemon=True)
        self.process.start()
        child.close()
        return False

    @exclusive
    def warmup(self):
        """只加载工作进程和本地模型，不调用付费模型、不创建用户会话。"""
        started = time.monotonic()
        self.start()
        if not self.ready:
            try:
                if self.connection is None or not self.connection.poll(min(60, self.settings.agent_max_seconds)):
                    raise RuntimeError("Agent预热超时")
                message = self.connection.recv()
                if not isinstance(message, dict) or message.get("worker_ready") is not True:
                    raise RuntimeError("Agent预热未成功")
                self.ready = True
            except Exception:
                self.close()
                raise
        return {"wall_ms": round((time.monotonic() - started) * 1000, 1), "ready": True}

    @exclusive
    def ask(self, question, filters, strategy, fusion, diversify, enable_llm, memory, conversation, *, started=None):
        settings = self.settings
        started = time.monotonic() if started is None else started
        trace = Trace()
        observed_tools: list[dict] = []
        route = self.service.router.route(question, filters)
        trace.set(route=route.to_dict(), strategy=route.strategy, gate=True)
        if memory:
            trace.set(memory=memory)

        def refusal(status, reason, detail):
            if settings.agent_mode == "multi":
                trace.set(tools=observed_tools)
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
        reused = self.start()
        connection = self.connection
        assert connection is not None
        try:
            connection.send({"question": question, "filters": filters, "strategy": strategy, "fusion": fusion,
                "diversify": diversify, "conversation": conversation, "memory": memory,
                "started": started, "trace_id": trace.id})
            deadline = started + settings.agent_max_seconds
            active_tool = None
            tool_deadline = deadline
            while True:
                remaining = min(deadline, tool_deadline) - time.monotonic()
                if remaining <= 0 or not connection.poll(remaining):
                    detail = "tool_timeout:" + active_tool["tool"] if active_tool is not None else "wall_time"
                    self.close()
                    return refusal("budget_exceeded", "本次任务已达到时间或工具预算上限，工作进程已终止。", detail)
                result = connection.recv()
                if isinstance(result, dict) and result.get("worker_ready") is True and active_tool is None and not self.ready:
                    self.ready = True
                    continue
                if isinstance(result, dict) and "tool_event" in result:
                    from invest_rag.tools.registry import TOOL_TIMEOUTS

                    event = result["tool_event"]
                    if event.get("tool") not in TOOL_TIMEOUTS or settings.agent_mode not in {"multi", "crag"}:
                        raise OSError("invalid_worker_protocol")
                    if event.get("phase") == "start" and active_tool is None:
                        active_tool = event
                        observed_tools.append({"id": event.get("id"), "tool": event["tool"],
                            "arguments": event.get("arguments", {}), "depends_on": event.get("depends_on", []),
                            "status": "started_worker_result_unavailable", "timeout_seconds": TOOL_TIMEOUTS[event["tool"]]})
                        tool_deadline = min(deadline, time.monotonic() + TOOL_TIMEOUTS[event["tool"]])
                    elif (event.get("phase") == "end" and active_tool is not None
                          and event.get("id") == active_tool["id"] and event.get("tool") == active_tool["tool"]):
                        if time.monotonic() >= tool_deadline:
                            self.close()
                            return refusal("budget_exceeded", "工具已超过时间预算，结果已丢弃。", "tool_timeout:" + event["tool"])
                        observed_tools[-1]["status"] = "returned_worker_result_unavailable"
                        active_tool, tool_deadline = None, deadline
                    else:
                        raise OSError("invalid_worker_protocol")
                    continue
                if active_tool is not None:
                    raise OSError("incomplete_tool_protocol")
                break
            if not isinstance(result, Answer):
                self.close()
                return refusal("tool_failure", "工作进程未返回有效证据结果。", "worker_failure")
            if result.trace.get("trace_id") != trace.id or result.question != question:
                self.close()
                return refusal("tool_failure", "工作进程响应与请求不匹配，已丢弃并重建。", "response_mismatch")
            if time.monotonic() - started >= settings.agent_max_seconds:
                self.close()
                return refusal("budget_exceeded", "本次任务已达到时间预算上限，结果已停止返回。", "wall_time")
            wall_ms = round((time.monotonic() - started) * 1000, 1)
            result.trace["agent_runtime"] = {"wall_ms": wall_ms, "worker_reused": reused}
            result.trace["workflow_ms"] = result.trace.get("latency_ms", 0)
            result.trace["latency_ms"] = wall_ms  # 冷启动、加载与IPC必须计入总耗时。
            return result
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            return refusal("tool_failure", "工作进程调用失败，未生成缺少证据的回答。", "worker_disconnected")
