"""分层记忆与Redis协议验收；模拟引擎和真实Redis分开记录，绝不FLUSHDB。"""

import argparse
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from invest_rag.core.config import ROOT
from invest_rag.memory.persistence import MemoryConflict, RedisSessionStore
from invest_rag.memory.session import Turn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-redis", action="store_true", help="连接本地.env的RAG_REDIS_URL，不打印连接串")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/layered-memory.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("结果已存在，请另指定--output")
    namespace = "investrag:verification:" + uuid.uuid4().hex
    fake_server, thread = None, None
    if args.live_redis:
        url = os.getenv("RAG_REDIS_URL", "redis://127.0.0.1:6379/0")
    else:
        import fakeredis

        fake_server = fakeredis.TcpFakeServer(("127.0.0.1", 0), server_type="redis")
        fake_server.daemon_threads = True
        thread = threading.Thread(target=fake_server.serve_forever, daemon=True)
        thread.start()
        url = f"redis://127.0.0.1:{fake_server.server_address[1]}/0"
    first, second = None, None
    try:
        first = RedisSessionStore(url, ttl=60, namespace=namespace)
        session = first.get("sample")
        for i in range(20):
            session.record(Turn(i + 1, "贵州茅台2024年营业收入", "贵州茅台2024年营业收入", ["贵州茅台"], ["2024"],
                                "answered", "FILTER", ["贵州茅台·2024"], "协议测试片段，不是业务测量"))
        second = RedisSessionStore(url, ttl=60, namespace=namespace)
        restored = second.get("sample")
        question, _ = restored.resolve("它的研发投入呢？", ["贵州茅台"])
        stats = restored.stats()
        checks = {"restored_after_new_client": restored.total_turns == 20,
                  "three_layers_nonempty": stats["layers"]["recent"] > 0 and stats["layers"]["summary_chars"] > 0 and stats["layers"]["episodic"] > 0,
                  "followup_subject_inherited": "贵州茅台2024年" in question,
                  "ttl_present": 0 < second.inspect("sample")["ttl_seconds"] <= 60,
                  "context_bounded": len(restored.context_block()) <= 5000}
        restored.record(Turn(21, "研发投入", question, ["贵州茅台"], ["2024"], "answered", "FILTER", ["贵州茅台·2024"]))
        conflict = False
        try:
            first.save(session)
        except MemoryConflict:
            conflict = True
        checks["stale_writer_rejected"] = conflict
        checks["single_session_delete"] = second.drop("sample") and second.inspect("sample") is None
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if all(checks.values()) else "failed",
                  "engine": "Redis service" if args.live_redis else "fakeredis TcpFakeServer (RESP simulator)",
                  "live_redis_verified": args.live_redis, "checks": checks, "stats_before_last_turn": stats,
                  "scope": "真实redis-py客户端和TCP协议；测试数据非财报答案，模拟结果不冒充真实Redis服务验收"}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
        if not all(checks.values()):
            raise SystemExit(1)
    finally:
        for store in [first, second]:
            if store is not None:
                try:
                    store.drop("sample")
                    store.client.delete(store.index)  # 只删除本轮随机命名空间的索引。
                finally:
                    store.close()
        if fake_server is not None:
            fake_server.shutdown()
            fake_server.server_close()
        if thread is not None:
            thread.join(timeout=2)


if __name__ == "__main__":
    main()
