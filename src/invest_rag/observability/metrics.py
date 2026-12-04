"""进程内指标：按状态/路由策略/门控原因/生成模式计数，延迟分位数，拒答率。无外部依赖服务。"""

import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np


class Metrics:
    def __init__(self):
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.counters: Counter[str] = Counter()
        self.latencies = defaultdict(list)
        self._lock = threading.Lock()

    def record(self, answer):
        trace = answer.trace
        with self._lock:
            self.counters["ask_total"] += 1
            self.counters[f"status:{answer.status}"] += 1
            self.counters[f"route:{trace.get('route', {}).get('strategy', 'unknown')}"] += 1
            self.counters[f"strategy_final:{trace.get('strategy', 'unknown')}"] += 1
            self.counters[f"gate_reason:{trace.get('gate_reason', 'unknown')}"] += 1
            self.counters[f"mode:{answer.mode}"] += 1
            rerank = trace.get("rerank", {})
            self.counters[f"rerank:{'on' if rerank.get('enabled') else 'off'}"] += 1
            if trace.get("injection_quarantined"):
                self.counters["injection_quarantined"] += 1
            if trace.get("memory"):
                self.counters["with_session"] += 1
            self.latencies["ask_ms"].append(float(trace.get("latency_ms", 0.0)))

    @staticmethod
    def _percentile(values, q):
        return round(float(np.percentile(values, q)), 1) if values else None

    def snapshot(self):
        with self._lock:
            total = self.counters["ask_total"]
            refused = sum(v for k, v in self.counters.items() if k.startswith("status:") and k != "status:answered")
            latencies = list(self.latencies["ask_ms"])
            counters = dict(sorted(self.counters.items()))
        return {
            "started_at": self.started_at,
            "ask_total": total,
            "answered": counters.get("status:answered", 0),
            "refusal_rate": round(refused / total, 4) if total else None,
            "latency_ms": {"p50": self._percentile(latencies, 50), "p95": self._percentile(latencies, 95)},
            "counters": counters,
        }
