"""可选Redis持久化，JSON+TTL+乐观事务；未启用时不建立Redis连接。"""

import json
import os
import re
import time

from invest_rag.memory.layered import LayeredSession, LayeredSessionStore
from invest_rag.memory.session import SessionStore


class MemoryStoreError(RuntimeError):
    pass


class MemoryConflict(MemoryStoreError):
    pass


def valid_id(value):
    return bool(value and re.fullmatch(r"[A-Za-z0-9]{1,32}", value))


class RedisSessionStore:
    backend = "redis"

    def __init__(self, url=None, client=None, ttl=86400, limit=100, namespace="investrag:memory:v1"):
        if not 60 <= ttl <= 604800 or not 1 <= limit <= 1000 or not re.fullmatch(r"[A-Za-z0-9:_-]{1,80}", namespace):
            raise ValueError("Redis会话TTL、容量或命名空间不合法")
        import redis

        self.client = client if client is not None else redis.Redis.from_url(
            url or "redis://127.0.0.1:6379/0", decode_responses=True,
            socket_connect_timeout=2, socket_timeout=2)
        self.ttl, self.limit, self.namespace = ttl, limit, namespace
        self.index = namespace + ":index"
        try:
            self.client.ping()
        except redis.RedisError as exc:
            self.client.close()
            raise MemoryStoreError("已选择Redis记忆，但服务不可用") from exc

    def key(self, session_id):
        if not valid_id(session_id):
            raise ValueError("会话ID不合法")
        return self.namespace + ":session:" + session_id

    def get(self, session_id):
        import redis

        if not valid_id(session_id):
            return LayeredSession(on_record=self.save)
        try:
            raw = self.client.get(self.key(session_id))
            return LayeredSession.decode(raw, session_id, self.save) if raw else LayeredSession(session_id, self.save)
        except (redis.RedisError, ValueError) as exc:
            raise MemoryStoreError("Redis会话读取或快照校验失败") from exc

    def save(self, session):
        import redis

        key = self.key(session.id)
        try:
            with self.client.pipeline() as pipe:
                pipe.watch(key, self.index)
                raw = pipe.get(key)
                current_revision = json.loads(raw)["revision"] if raw else 0
                if current_revision != session.revision:
                    raise MemoryConflict("会话已更新或过期，请重新读取后重试")
                payload = session.encode(session.revision + 1)
                members = [m.decode() if isinstance(m, bytes) else str(m) for m in pipe.zrange(self.index, 0, -1)]
                ordered = [m for m in members if m != session.id] + [session.id]
                evicted = ordered[:-self.limit]
                pipe.multi()
                pipe.set(key, payload, ex=self.ttl)
                pipe.zadd(self.index, {session.id: time.time()})
                pipe.expire(self.index, self.ttl)
                if evicted:
                    pipe.delete(*(self.key(s) for s in evicted))
                    pipe.zrem(self.index, *evicted)
                pipe.execute()
            session.revision += 1
        except redis.WatchError as exc:
            raise MemoryConflict("会话并发更新，请重新读取后重试") from exc
        except (redis.RedisError, ValueError, KeyError, TypeError) as exc:
            raise MemoryStoreError("Redis会话保存失败") from exc

    def drop(self, session_id):
        import redis

        if not valid_id(session_id):
            return False
        try:
            with self.client.pipeline() as pipe:
                pipe.delete(self.key(session_id))
                pipe.zrem(self.index, session_id)
                result = pipe.execute()
            return bool(result[0])
        except redis.RedisError as exc:
            raise MemoryStoreError("Redis会话删除失败") from exc

    def inspect(self, session_id):
        import redis

        if not valid_id(session_id):
            return None
        try:
            if not self.client.exists(self.key(session_id)):
                return None
            session = self.get(session_id)
            return {"backend": self.backend, "session_id": session.id, "ttl_seconds": self.client.ttl(self.key(session_id)),
                    "stats": session.stats()}
        except redis.RedisError as exc:
            raise MemoryStoreError("Redis会话状态读取失败") from exc

    def close(self):
        self.client.close()


def make_session_store():
    backend = os.getenv("RAG_MEMORY_BACKEND", "legacy")
    if backend == "legacy":
        return SessionStore()
    if backend == "layered":
        return LayeredSessionStore()
    if backend == "redis":
        return RedisSessionStore(os.getenv("RAG_REDIS_URL"), ttl=int(os.getenv("RAG_MEMORY_TTL_SECONDS", "86400")))
    raise ValueError("RAG_MEMORY_BACKEND须为legacy、layered或redis")
