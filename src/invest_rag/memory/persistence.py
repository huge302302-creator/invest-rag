"""Redis永久检查点和逐轮历史；可选工作快照TTL不影响长期保留。"""

import json
import os
import re
import time
from dataclasses import asdict

from invest_rag.memory.layered import LayeredSession, LayeredSessionStore, StoredTurn
from invest_rag.memory.session import SessionStore, Turn
from invest_rag.retrieval.lexical import tokens


class MemoryStoreError(RuntimeError):
    pass


class MemoryConflict(MemoryStoreError):
    pass


def valid_id(value):
    return bool(value and re.fullmatch(r"[A-Za-z0-9]{1,32}", value))


class RedisSessionStore:
    backend = "redis"

    def __init__(self, url=None, client=None, ttl=0, limit=100, namespace="investrag:memory:v1"):
        if not (ttl == 0 or 60 <= ttl <= 604800) or not 1 <= limit <= 1000 or not re.fullmatch(r"[A-Za-z0-9:_-]{1,80}", namespace):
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

    def durable_key(self, session_id):
        return self.key(session_id) + ":durable"

    def history_key(self, session_id):
        return self.key(session_id) + ":history"

    def attach(self, session):
        session.recall_archive = lambda question, limit: self.recall_history(session.id, question, limit)
        return session

    def retain_existing(self):
        """迁移仍存在的旧快照；不删除数据，无法恢复升级前已过期或被裁掉的记录。"""
        count = 0
        for key in self.client.scan_iter(match=self.namespace + ":session:*"):
            key = key.decode() if isinstance(key, bytes) else key
            session_id = key.removeprefix(self.namespace + ":session:")
            if session_id.endswith(":durable"):
                sid = session_id.removesuffix(":durable")
                if valid_id(sid) and self.client.zscore(self.index, sid) is None:
                    import redis

                    with self.client.pipeline() as pipe:
                        pipe.watch(key)
                        if pipe.exists(key):
                            pipe.multi()
                            pipe.zadd(self.index, {sid: 0}, nx=True)
                            pipe.persist(self.index)
                            try:
                                pipe.execute()
                            except redis.WatchError:
                                pass  # 并发保存或删除也会更新目录。
            elif valid_id(session_id):
                self.get(session_id)
                count += 1
        return count

    def retain_legacy(self, session, raw):
        import redis

        key, durable = self.key(session.id), self.durable_key(session.id)
        try:
            with self.client.pipeline() as pipe:
                pipe.watch(key, durable)
                existing = pipe.get(durable)
                if (existing and LayeredSession.decode(existing, session.id).revision >= session.revision) or pipe.get(key) != raw:
                    return
                records = {str(t.index): StoredTurn(**asdict(t)).model_dump_json() for t in [*session.archive, *session.turns]}
                pipe.multi()
                pipe.set(durable, raw)
                pipe.persist(key)
                pipe.zadd(self.index, {session.id: 0}, nx=True)
                pipe.persist(self.index)
                if records:
                    for index, value in records.items():
                        pipe.hsetnx(self.history_key(session.id), index, value)
                pipe.execute()
        except redis.WatchError as exc:
            raise MemoryConflict("旧会话迁移时发生并发更新，请重试") from exc

    def get(self, session_id):
        import redis

        if not valid_id(session_id):
            return self.attach(LayeredSession(on_record=self.save))
        try:
            hot, durable = self.client.mget(self.key(session_id), self.durable_key(session_id))
            raw = durable or hot
            if hot and durable and LayeredSession.decode(hot, session_id).revision > LayeredSession.decode(durable, session_id).revision:
                raw = hot  # 滚动升级时旧进程可能最后写入工作快照，迁移保留较新修订。
            session = LayeredSession.decode(raw, session_id, self.save) if raw else LayeredSession(session_id, self.save)
            if hot and raw == hot:
                self.retain_legacy(session, hot)
            return self.attach(session)
        except (redis.RedisError, ValueError) as exc:
            raise MemoryStoreError("Redis会话读取或快照校验失败") from exc

    def save(self, session):
        import redis

        key, durable = self.key(session.id), self.durable_key(session.id)
        try:
            with self.client.pipeline() as pipe:
                pipe.watch(key, durable)
                snapshots = pipe.mget(key, durable)
                current_revision = max((json.loads(raw)["revision"] for raw in snapshots if raw), default=0)
                if current_revision != session.revision:
                    raise MemoryConflict("会话已更新或过期，请重新读取后重试")
                payload = session.encode(session.revision + 1)
                pipe.multi()
                pipe.set(key, payload, ex=self.ttl or None)
                pipe.set(durable, payload)  # 无TTL；工作快照即使过期也可恢复。
                if session.turns:
                    latest = session.turns[-1]
                    pipe.hsetnx(self.history_key(session.id), str(latest.index), StoredTurn(**asdict(latest)).model_dump_json())
                pipe.persist(self.history_key(session.id))
                pipe.zadd(self.index, {session.id: time.time()})
                pipe.persist(self.index)  # 会话数上限不再删除长期记录。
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
                pipe.delete(self.key(session_id), self.durable_key(session_id), self.history_key(session_id))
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
            if not self.client.exists(self.key(session_id), self.durable_key(session_id)):
                return None
            session = self.get(session_id)
            return {"backend": self.backend, "session_id": session.id, "ttl_seconds": self.client.ttl(self.key(session_id)),
                    "stats": session.stats(), "long_term": {"turns": self.client.hlen(self.history_key(session_id)),
                    "ttl_seconds": self.client.ttl(self.durable_key(session_id)), "retention": "until_explicit_delete"}}
        except redis.RedisError as exc:
            raise MemoryStoreError("Redis会话状态读取失败") from exc

    def recall_history(self, session_id, question, limit=2):
        import redis

        terms, ranked = set(tokens(question)), []
        try:
            for _, raw in self.client.hscan_iter(self.history_key(session_id), count=100):
                stored = StoredTurn.model_validate_json(raw)
                score = len(terms & set(tokens(stored.resolved_question)))
                if score and stored.status == "answered" and stored.citations:
                    ranked.append((score, stored.index, Turn(**stored.model_dump())))
                    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    del ranked[limit:]
            return [item[2] for item in ranked]
        except (redis.RedisError, ValueError) as exc:
            raise MemoryStoreError("长期记忆召回失败") from exc

    def list_sessions(self, offset=0, limit=50):
        import redis

        if not 0 <= offset <= 1_000_000 or not 1 <= limit <= 100:
            raise ValueError("会话分页参数不合法")
        try:
            result = []
            for value in self.client.zrevrange(self.index, offset, offset + limit - 1):
                sid = value.decode() if isinstance(value, bytes) else value
                session = self.get(sid)
                if session.total_turns:
                    result.append({"session_id": sid, "turns": session.total_turns,
                                   "last_question": session.turns[-1].question if session.turns else "历史会话"})
            return result
        except redis.RedisError as exc:
            raise MemoryStoreError("会话目录读取失败") from exc

    def close(self):
        self.client.close()


def make_session_store():
    backend = os.getenv("RAG_MEMORY_BACKEND", "legacy")
    if backend == "legacy":
        return SessionStore()
    if backend == "layered":
        return LayeredSessionStore()
    if backend == "redis":
        store = RedisSessionStore(os.getenv("RAG_REDIS_URL"), ttl=int(os.getenv("RAG_MEMORY_TTL_SECONDS", "0")))
        try:
            store.retain_existing()
            return store
        except Exception:
            store.close()
            raise
    raise ValueError("RAG_MEMORY_BACKEND须为legacy、layered或redis")
