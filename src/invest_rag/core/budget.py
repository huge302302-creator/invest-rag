"""逐问预算。输入按UTF-8字节保守预留，实际提供方token用量另记。"""

import json
import time


class BudgetExceeded(RuntimeError):
    pass


class RequestBudget:
    def __init__(self, settings, started=None, clock=time.monotonic):
        self.settings, self.clock = settings, clock
        self.started = clock() if started is None else started
        self.retrievals = 0
        self.reserved_tokens = 0
        self.calls: list[dict] = []

    def check(self):
        if self.clock() - self.started >= self.settings.agent_max_seconds:
            raise BudgetExceeded("wall_time")

    def remaining(self):
        self.check()
        return self.settings.agent_max_seconds - (self.clock() - self.started)

    def retrieve(self):
        self.check()
        if self.retrievals >= self.settings.agent_max_retrievals:
            raise BudgetExceeded("retrieval_count")
        self.retrievals += 1

    def reserve(self, messages, output_tokens, purpose):
        self.check()
        amount = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 64 + output_tokens
        if self.reserved_tokens + amount > self.settings.agent_max_tokens:
            raise BudgetExceeded("token_reservation")
        self.reserved_tokens += amount
        record = {"purpose": purpose, "reserved_tokens": amount, "output_limit": output_tokens,
                  "usage": None, "completed": False}
        self.calls.append(record)
        return record

    def complete(self, record, usage):
        record["completed"] = True
        if usage is not None:
            if (not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0
                    for k in ["input_tokens", "output_tokens", "total_tokens"])):
                raise ValueError("提供方token用量结构无效")
            record["usage"] = usage
            if usage["input_tokens"] + usage["output_tokens"] != usage["total_tokens"]:
                raise ValueError("提供方token用量合计不一致")
            if usage["output_tokens"] > record["output_limit"]:
                raise BudgetExceeded("provider_output_limit")
            if usage["total_tokens"] > record["reserved_tokens"]:
                raise BudgetExceeded("provider_usage_exceeds_reservation")
        self.check()

    def to_dict(self):
        complete = all(c["completed"] and c["usage"] is not None for c in self.calls)
        return {"retrievals": self.retrievals, "max_retrievals": self.settings.agent_max_retrievals,
                "reserved_tokens": self.reserved_tokens, "max_tokens": self.settings.agent_max_tokens,
                "reservation_protocol": "UTF-8 request bytes + 64 framing units + max output tokens; no refunds",
                "actual_tokens": sum(c["usage"]["total_tokens"] for c in self.calls) if complete else None,
                "elapsed_ms": round((self.clock() - self.started) * 1000, 1),
                "max_seconds": self.settings.agent_max_seconds, "llm_calls": self.calls}
