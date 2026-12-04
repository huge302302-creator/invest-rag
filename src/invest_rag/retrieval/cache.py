"""独立Redis检索缓存；只缓存候选ID/分数，故障退回真实检索，不缓存答案或记忆。"""

import hashlib
import json
import os
import threading
from dataclasses import asdict
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from invest_rag.core.models import Hit

PREFIX = "investrag:retrieval:v1:"
MAX_PAYLOAD = 256_000


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def endpoint(url):
    parsed = urlsplit(url)
    host = (parsed.hostname or "localhost").lower()
    return ("loopback" if host in {"localhost", "127.0.0.1", "::1"} else host, parsed.port or 6379)


class CachedHit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    chunk_id: str = Field(max_length=128)
    score: float
    dense_score: float
    bm25_score: float
    coverage: float = Field(ge=0, le=1)
    dense_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    fused_rank: int | None = Field(default=None, ge=1)
    rerank_score: float | None = None


class CachedResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: int = Field(default=1, ge=1, le=1)
    identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    hits: list[CachedHit] = Field(max_length=1000)
    candidates: list[str] = Field(max_length=10000)
    rerank: dict


class RedisRetrievalCache:
    def __init__(self, url=None, ttl=900, client=None, memory_url=None):
        if not 1 <= ttl <= 86400:
            raise ValueError("检索缓存TTL须为1至86400秒")
        import redis

        self._tls = threading.local()
        self.client = client if client is not None else redis.Redis.from_url(
            url or "redis://127.0.0.1:6380/0", decode_responses=True,
            socket_connect_timeout=.5, socket_timeout=.5)
        self.ttl = ttl
        self.memory_url = memory_url
        self.isolation_verified = memory_url is None

    @property
    def status(self):
        return getattr(self._tls, "status", "ready")

    @status.setter
    def status(self, value):
        self._tls.status = value

    def verify_isolation(self):
        import redis

        if self.isolation_verified:
            return True
        memory = redis.Redis.from_url(self.memory_url, socket_connect_timeout=.5, socket_timeout=.5)
        try:
            # 检查进程标识，防止两个不同DNS名称或DB实际指向同一实例。
            memory_id = memory.info("server")["run_id"]
            cache_id = self.client.info("server")["run_id"]
            if memory_id == cache_id:
                raise ValueError("记忆与缓存实际连接了同一Redis进程，拒绝使用共享实例")
            self.isolation_verified = True
            return True
        except redis.RedisError:
            self.status = "unavailable"
            return False
        finally:
            memory.close()

    def get(self, identity, chunks, filters):
        import redis

        if not self.verify_isolation():
            return None
        key = PREFIX + identity
        try:
            raw = self.client.get(key)
            self.status = "miss"
            if raw is None:
                return None
            if len(raw.encode() if isinstance(raw, str) else raw) > MAX_PAYLOAD:
                raise ValueError("缓存超出大小限制")
            result = CachedResult.model_validate_json(raw)
            if result.identity != identity or len({h.chunk_id for h in result.hits}) != len(result.hits):
                raise ValueError("缓存标识或候选不合法")
            hits = []
            for hit in result.hits:
                chunk = chunks[hit.chunk_id]
                if not all(getattr(chunk, k) in (v if isinstance(v, list) else [v]) for k, v in filters.items()):
                    raise ValueError("缓存候选越过主体过滤")
                hits.append(Hit(chunk=chunk, **hit.model_dump(exclude={"chunk_id"})))
            self.status = "hit"
            return hits, result.candidates, result.rerank
        except (ValueError, KeyError, TypeError):
            self.status = "invalid"
            try:
                self.client.delete(key)
            except redis.RedisError:
                pass
            return None
        except redis.RedisError:
            self.status = "unavailable"
            return None

    def put(self, identity, hits, candidates, rerank):
        import redis

        if not self.verify_isolation():
            return
        try:
            result = CachedResult(identity=identity,
                hits=[CachedHit(chunk_id=h.chunk.id, **{k: v for k, v in asdict(h).items() if k != "chunk"}) for h in hits],
                candidates=candidates, rerank=rerank)
            raw = result.model_dump_json()
            if len(raw.encode()) > MAX_PAYLOAD:
                self.status = "oversize"
                return
            self.client.set(PREFIX + identity, raw, ex=self.ttl)
        except (redis.RedisError, ValueError, TypeError):
            self.status = "write_failed"

    def clear(self):
        """只逐键删除检索命名空间；禁用FLUSHDB/FLUSHALL。"""
        if not self.verify_isolation():
            return 0
        removed = 0
        for key in self.client.scan_iter(match=PREFIX + "*"):
            removed += self.client.delete(key)
        return removed

    def close(self):
        self.client.close()


def make_retrieval_cache(settings):
    if not settings.retrieval_cache_enabled:
        return None
    url = os.getenv("RAG_REDIS_CACHE_URL", "redis://127.0.0.1:6380/0")
    if endpoint(url) == endpoint(os.getenv("RAG_REDIS_URL", "redis://127.0.0.1:6379/0")):
        raise ValueError("记忆与检索缓存必须使用不同Redis实例，不能仅分DB")
    return RedisRetrievalCache(url, ttl=int(os.getenv("RAG_RETRIEVAL_CACHE_TTL_SECONDS", "900")),
                               memory_url=os.getenv("RAG_REDIS_URL", "redis://127.0.0.1:6379/0"))
