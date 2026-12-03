"""真实双Redis验收：永久历史、检索命中/失效、清缓存与进程重启隔离。"""

import argparse
import json
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT
from invest_rag.interfaces.cli import load_service
from invest_rag.memory.persistence import RedisSessionStore
from invest_rag.memory.session import Turn
from invest_rag.retrieval.cache import PREFIX, RedisRetrievalCache


def restart(docker, service):
    subprocess.run([docker, "compose", "-f", "compose.redis.yaml", "restart", service], cwd=ROOT, check=True, timeout=45)


def wait(client):
    for _ in range(50):
        try:
            if client.ping():
                return
        except Exception:
            time.sleep(.2)
    raise RuntimeError("Redis重启后未恢复")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/redis-isolation-live.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    namespace = "investrag:verification:" + uuid.uuid4().hex
    memory = RedisSessionStore(os.getenv("RAG_REDIS_URL"), namespace=namespace, ttl=0, limit=1)
    cache = RedisRetrievalCache(os.getenv("RAG_REDIS_CACHE_URL"))
    service = None
    try:
        mi, ci = memory.client.info("server"), cache.client.info("server")
        checks = {"different_redis_processes": mi["run_id"] != ci["run_id"],
                  "memory_noeviction": memory.client.config_get("maxmemory-policy")["maxmemory-policy"] == "noeviction",
                  "memory_aof_always": memory.client.config_get("appendfsync")["appendfsync"] == "always",
                  "cache_lru": cache.client.config_get("maxmemory-policy")["maxmemory-policy"] == "allkeys-lru"}
        session = memory.get("keep")
        session.record(Turn(1, "比亚迪电池产能", "比亚迪电池产能", ["比亚迪"], ["2024"],
                            "answered", "FILTER", ["公开合成标签"], "合成测试记忆，不是财务事实"))
        for index in range(110):
            session.record(Turn(index + 2, "贵州茅台2024年营业收入", "贵州茅台2024年营业收入", ["贵州茅台"], ["2024"],
                                "answered", "FILTER", ["公开合成标签"], "合成测试记忆"))
        memory.get("another").record(Turn(1, "独立会话", "独立会话", [], [], "insufficient_evidence", "FILTER"))
        checks["all_111_turns_retained"] = memory.client.hlen(memory.history_key("keep")) == 111
        checks["oldest_event_recalled"] = memory.get("keep").recall("电池产能")[0].index == 1
        checks["session_limit_does_not_delete"] = memory.get("keep").total_turns == 111
        checks["long_term_has_no_ttl"] = memory.client.ttl(memory.durable_key("keep")) == -1
        service = load_service()
        query = "贵州茅台2024年营业收入是多少？隔离验证" + uuid.uuid4().hex[:8]
        first, filters = service.retriever.search(query)
        first_status = dict(service.retriever.last_cache)
        second, second_filters = service.retriever.search(query)
        checks["real_bge_cache_miss_then_hit"] = first_status["status"] == "miss" and service.retriever.last_cache["status"] == "hit"
        checks["cached_candidates_identical"] = bool(first) and filters == second_filters and [h.to_dict() for h in first] == [h.to_dict() for h in second]
        keys = list(cache.client.scan_iter(match=PREFIX + "*"))
        checks["cache_has_ttl"] = bool(keys) and all(0 < cache.client.ttl(key) <= 900 for key in keys)
        cache.clear()
        checks["cache_clear_preserves_memory"] = memory.get("keep").total_turns == 111 and memory.client.hlen(memory.history_key("keep")) == 111
        service.retriever.search(query)
        checks["cache_recomputed_after_clear"] = service.retriever.last_cache["status"] == "miss"
        # 实际到期一个独立测试项，不修改生产缓存TTL。
        identity = uuid.uuid4().hex + uuid.uuid4().hex
        cache.client.set(PREFIX + identity, "test", px=30)
        time.sleep(.06)
        checks["cache_expiration_preserves_memory"] = not cache.client.exists(PREFIX + identity) and memory.get("keep").total_turns == 111
        before_evicted = cache.client.info("stats")["evicted_keys"]
        pressure_prefix = PREFIX + "pressure:" + uuid.uuid4().hex + ":"
        for index in range(80):
            cache.client.set(pressure_prefix + str(index), "x" * 1_000_000, ex=60)
        checks["cache_lru_eviction_observed"] = cache.client.info("stats")["evicted_keys"] > before_evicted
        checks["cache_pressure_preserves_memory"] = memory.get("keep").total_turns == 111 and memory.client.hlen(memory.history_key("keep")) == 111
        for key in cache.client.scan_iter(match=pressure_prefix + "*"):
            cache.client.delete(key)
        subprocess.run([args.docker, "compose", "-f", "compose.redis.yaml", "stop", "redis-cache"], cwd=ROOT, check=True, timeout=45)
        try:
            fallback, _ = service.retriever.search(query)
            checks["cache_outage_falls_back"] = [h.to_dict() for h in fallback] == [h.to_dict() for h in first]
            checks["cache_outage_preserves_memory"] = memory.get("keep").total_turns == 111
        finally:
            subprocess.run([args.docker, "compose", "-f", "compose.redis.yaml", "start", "redis-cache"], cwd=ROOT, check=True, timeout=45)
            wait(cache.client)
        restart(args.docker, "redis-cache")
        wait(cache.client)
        checks["cache_restart_preserves_memory"] = memory.get("keep").total_turns == 111
        restart(args.docker, "redis")
        wait(memory.client)
        checks["memory_restart_retains_full_history"] = memory.get("keep").total_turns == 111 and memory.client.hlen(memory.history_key("keep")) == 111
        checks["oldest_event_recalled_after_restart"] = memory.get("keep").recall("电池产能")[0].index == 1
        snapshot = memory.inspect("keep")
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if all(checks.values()) else "failed",
                  "checks": checks, "memory": snapshot, "first_cache_status": first_status,
                  "redis_version": mi["redis_version"], "scope": "真实双Redis、BGE检索及111条合成记忆；缓存不包含答案，未调用付费模型，不计作财务语义正确率"}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
        if not all(checks.values()):
            raise SystemExit(1)
    finally:
        for sid in ["keep", "another"]:
            memory.drop(sid)
        memory.client.delete(memory.index)
        memory.close()
        cache.close()
        if service is not None:
            service.close()


if __name__ == "__main__":
    main()
