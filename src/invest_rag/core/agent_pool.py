"""有界进程池：每个租约独占一个 Runner/Pipe，排队时间计入请求期限。"""

import os
import threading
import time
from collections import deque

from invest_rag.core.agent_runner import IsolatedAgentRunner
from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer
from invest_rag.observability.trace import Trace


def available_memory_mb():
    if os.name == "nt":
        import ctypes
        import struct

        buffer = ctypes.create_string_buffer(64)
        ctypes.c_uint.from_buffer(buffer).value = 64
        if not getattr(ctypes, "windll").kernel32.GlobalMemoryStatusEx(ctypes.byref(buffer)):
            raise OSError("无法读取系统可用内存")
        return struct.unpack_from("Q", buffer, 16)[0] / 1024 ** 2
    from pathlib import Path

    values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(values["MemAvailable"].split()[0]) / 1024


class AgentPool:
    def __init__(self, service, runner_factory=IsolatedAgentRunner):
        self.service, self.settings = service, service.settings.agent_profile()
        self.runners = [runner_factory(service) for _ in range(self.settings.agent_workers)]
        self._available = deque(enumerate(self.runners))
        self._condition = threading.Condition()
        self._waiting = 0
        self._closed = False

    def warmup(self):
        floor = int(os.getenv("RAG_AGENT_MIN_FREE_MB", "0"))
        warmed = []
        try:
            for runner in self.runners:
                if floor and available_memory_mb() < floor:
                    raise MemoryError("可用内存低于Agent启动保护线")
                warmed.append(runner.warmup())
                if floor and available_memory_mb() < floor:
                    raise MemoryError("Agent预热后可用内存低于保护线")
        except Exception:
            self.close()
            raise
        return {"ready": True, "workers": warmed}

    def ask(self, question, filters, strategy, fusion, diversify, enable_llm, memory, conversation):
        started = time.monotonic()
        deadline = started + min(self.settings.agent_queue_seconds, self.settings.agent_max_seconds)
        with self._condition:
            if not self._closed and not self._available and self._waiting < self.settings.agent_queue_capacity:
                self._waiting += 1
                try:
                    while not self._closed and not self._available:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._condition.wait(remaining)
                finally:
                    self._waiting -= 1
            if self._closed or not self._available:
                trace = Trace().set(route=self.service.router.route(question, filters).to_dict(),
                                    strategy="REFUSE", gate_reason="capacity_exceeded")
                if memory:
                    trace.set(memory=memory)
                trace.step("queue", status="capacity_exceeded")
                return Answer(question, "问答服务繁忙，请稍后重试。\n\n" + DISCLAIMER,
                              "capacity_exceeded", "refusal", "进程池已满或排队超时", trace=trace.to_dict())
            slot, runner = self._available.popleft()
        wait_ms = round((time.monotonic() - started) * 1000, 1)
        try:
            result = runner.ask(question, filters, strategy, fusion, diversify, enable_llm, memory, conversation,
                                started=started)
            result.trace.setdefault("agent_runtime", {}).update(worker_slot=slot, queue_ms=wait_ms)
            return result
        finally:
            with self._condition:
                self._available.append((slot, runner))
                self._condition.notify()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for runner in self.runners:
            runner.close()
