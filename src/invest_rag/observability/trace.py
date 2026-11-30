"""trace_id + 分步记录：任一问答可用 trace_id 还原完整决策路径（策略/候选/名次/精排改动/门控原因/耗时）。"""

import uuid
from time import perf_counter


class Trace:
    def __init__(self, trace_id=None):
        self.id = trace_id or uuid.uuid4().hex[:12]
        self.data = {"trace_id": self.id}
        self.steps = []
        self._last = perf_counter()

    def set(self, **fields):
        self.data.update(fields)
        return self

    def step(self, name, **fields):
        now = perf_counter()
        self.steps.append({"step": name, "ms": round((now - self._last) * 1000, 1), **fields})
        self._last = now

    def to_dict(self):
        return {**self.data, "steps": list(self.steps), "latency_ms": round(sum(s["ms"] for s in self.steps), 1)}
