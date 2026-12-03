import json
from dataclasses import replace

import fakeredis
import pytest
from test_layered_memory import turn
from test_pipeline import built as built

from invest_rag.core.pipeline import RAGService
from invest_rag.memory.layered import LayeredSession
from invest_rag.memory.persistence import MemoryConflict, RedisSessionStore
from invest_rag.retrieval.cache import PREFIX, RedisRetrievalCache, make_retrieval_cache
from invest_rag.retrieval.service import Retriever


def test_long_term_survives_context_compaction_and_session_capacity():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client, limit=1)
    session = store.get("long")
    session.record(replace(turn(), question="比亚迪电池产能", resolved_question="比亚迪电池产能"))
    for _ in range(110):
        session.record(turn())
    assert len(session.archive) <= 32 and all("电池" not in t.question for t in session.archive)
    restored = store.get("long")
    assert restored.recall("电池产能")[0].index == 1
    restored.recall_question = "电池产能"
    assert "比亚迪电池产能" in restored.context_block() and len(restored.context_block()) <= 5000
    store.get("another").record(turn())
    assert store.get("long").total_turns == 111
    assert client.hlen(store.history_key("long")) == 111
    assert client.ttl(store.history_key("long")) == client.ttl(store.durable_key("long")) == -1
    assert store.inspect("long")["long_term"]["turns"] == 111


def test_working_ttl_does_not_expire_checkpoint_history_or_directory():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client, ttl=60)
    old = store.get("persist")
    old.record(turn())
    client.expire(store.key("persist"), 0)
    assert store.get("persist").total_turns == 1
    assert store.inspect("persist")["long_term"]["ttl_seconds"] == -1
    assert store.list_sessions()[0]["session_id"] == "persist"
    newer = store.get("persist")
    newer.record(turn())
    with pytest.raises(MemoryConflict):
        old.record(turn())
    assert old.total_turns == 1  # 写入冲突不污染进程内状态。
    assert store.drop("persist")
    assert not client.exists(store.key("persist"), store.durable_key("persist"), store.history_key("persist"))
    with pytest.raises(MemoryConflict):
        newer.record(turn())


def test_legacy_snapshot_migration_preserves_existing_data_and_removes_expiry():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client)
    legacy = LayeredSession("old")
    for _ in range(8):
        legacy.record(turn())
    raw = legacy.encode()
    client.set(store.key("old"), raw, ex=60)
    client.zadd(store.index, {"old": 1})
    client.expire(store.index, 60)
    assert store.retain_existing() == 1
    assert store.get("old").total_turns == 8
    assert client.get(store.durable_key("old")) == raw
    assert client.hlen(store.history_key("old")) == 8
    assert client.ttl(store.key("old")) == client.ttl(store.index) == -1


def test_cache_hit_reuses_public_candidates_after_new_retriever(built, monkeypatch):
    settings, encoder, index = built
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = RedisRetrievalCache(client=client, ttl=60)
    first = Retriever(index, encoder, settings, cache=cache)
    hits, filters = first.search("营业收入", {"company": "甲公司"})
    assert first.last_cache["status"] == "miss"
    assert 0 < client.ttl(next(client.scan_iter(PREFIX + "*"))) <= 60
    second = Retriever(index, encoder, settings, cache=cache)
    monkeypatch.setattr(encoder, "encode", lambda *a, **k: pytest.fail("缓存命中不应再次编码查询"))
    cached, effective = second.search("营业收入", {"company": "甲公司"})
    assert second.last_cache["status"] == "hit" and filters == effective
    assert [h.to_dict() for h in hits] == [h.to_dict() for h in cached]
    assert first.last_candidates == second.last_candidates


@pytest.mark.parametrize("change", ["company", "query", "strategy", "fusion", "diversify", "top_k", "corpus", "model", "rerank"])
def test_cache_key_separates_scope_parameters_and_index_versions(built, change):
    settings, encoder, index = built
    cache = RedisRetrievalCache(client=fakeredis.FakeRedis(decode_responses=True))
    Retriever(index, encoder, settings, cache=cache).search("营业收入", {"company": "甲公司"})
    query, filters, options = "营业收入", {"company": "甲公司"}, {}
    if change == "company":
        filters = {"company": "乙公司"}
    elif change == "query":
        query = "研发投入"
    elif change == "strategy":
        options["strategy"] = "bm25"
    elif change == "fusion":
        options["fusion"] = "weighted"
    elif change == "diversify":
        options["diversify"] = False
    elif change == "top_k":
        options["top_k"] = 1
    elif change == "corpus":
        index.manifest = {**index.manifest, "revision": 2}
    elif change == "model":
        encoder.signature = "changed-model"
    elif change == "rerank":
        settings = replace(settings, rerank_candidates=1)
    retriever = Retriever(index, encoder, settings, cache=cache)
    retriever.search(query, filters, **options)
    assert retriever.last_cache["status"] == "miss"


def test_corrupt_or_cross_company_cache_cannot_bypass_scope(built):
    settings, encoder, index = built
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = RedisRetrievalCache(client=client)
    retriever = Retriever(index, encoder, settings, cache=cache)
    retriever.search("营业收入", {"company": "甲公司"})
    key = next(client.scan_iter(PREFIX + "*"))
    payload = json.loads(client.get(key))
    payload["hits"][0]["chunk_id"] = next(c.id for c in index.chunks if c.company == "乙公司")
    client.set(key, json.dumps(payload))
    hits, _ = retriever.search("营业收入", {"company": "甲公司"})
    assert retriever.last_cache["status"] == "invalid" and all(h.chunk.company == "甲公司" for h in hits)
    client.set(key, '{"version":999}')
    assert retriever.search("营业收入", {"company": "甲公司"})[0]
    assert retriever.last_cache["status"] == "invalid"


def test_cache_failure_falls_back_and_cache_clear_preserves_memory(built):
    settings, encoder, index = built
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    memory = RedisSessionStore(client=client)
    memory.get("keep").record(turn())
    cache = RedisRetrievalCache(client=client)
    retriever = Retriever(index, encoder, settings, cache=cache)
    expected = retriever.search("营业收入", {"company": "甲公司"})[0]
    assert cache.clear() == 1 and memory.get("keep").total_turns == 1
    server.connected = False
    actual = retriever.search("营业收入", {"company": "甲公司"})[0]
    assert [h.to_dict() for h in expected] == [h.to_dict() for h in actual]
    assert retriever.last_cache["status"] in {"unavailable", "write_failed"}


def test_cache_still_runs_current_gate_and_does_not_return_an_old_answer(built):
    settings, encoder, index = built
    cache = RedisRetrievalCache(client=fakeredis.FakeRedis(decode_responses=True))
    service = RAGService(index, encoder, settings)
    service.retriever = Retriever(index, encoder, settings, cache=cache)
    assert service.ask("甲公司2024年营业收入").status == "answered"
    service.settings = replace(settings, dense_threshold=2)
    result = service.ask("甲公司2024年营业收入")
    assert service.retriever.last_cache["status"] == "hit"
    assert result.status == "insufficient_evidence" and not result.sources


def test_cache_configuration_rejects_shared_instance_even_on_another_db(built, monkeypatch):
    settings, _, _ = built
    monkeypatch.setenv("RAG_REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("RAG_REDIS_CACHE_URL", "redis://127.0.0.1:6379/1")
    with pytest.raises(ValueError, match="不同Redis实例"):
        make_retrieval_cache(replace(settings, retrieval_cache_enabled=True))


def test_cache_rejects_same_process_behind_different_names(monkeypatch):
    import redis

    memory = fakeredis.FakeRedis()
    cache_client = fakeredis.FakeRedis()
    monkeypatch.setattr(memory, "info", lambda *a: {"run_id": "same-process"})
    monkeypatch.setattr(cache_client, "info", lambda *a: {"run_id": "same-process"})
    monkeypatch.setattr(redis.Redis, "from_url", lambda *a, **k: memory)
    cache = RedisRetrievalCache(client=cache_client, memory_url="redis://memory-alias:6379/0")
    with pytest.raises(ValueError, match="同一Redis进程"):
        cache.clear()


def test_migration_prefers_newer_legacy_writer_without_losing_durable_checkpoint():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client)
    session = store.get("rolling")
    session.record(turn())
    newer = LayeredSession.decode(session.encode(), "rolling")
    newer.record(turn())
    newer.revision += 1
    client.set(store.key("rolling"), newer.encode(), ex=60)
    restored = store.get("rolling")
    assert restored.total_turns == 2 and restored.revision == 2
    assert client.hlen(store.history_key("rolling")) == 2
    assert client.ttl(store.key("rolling")) == -1


def test_api_lists_preserved_sessions_and_explicit_delete_only(built, monkeypatch):
    from fastapi.testclient import TestClient

    from invest_rag.interfaces import api

    settings, encoder, index = built
    service = RAGService(index, encoder, settings)
    store = RedisSessionStore(client=fakeredis.FakeRedis(decode_responses=True))
    monkeypatch.setattr(api, "load_service", lambda: service)
    monkeypatch.setattr(api, "make_session_store", lambda: store)
    with TestClient(api.app) as client:
        first = client.post("/api/ask", json={"question": "甲公司2024年营业收入"}).json()
        second = client.post("/api/ask", json={"question": "甲公司2024年研发投入"}).json()
        ids = {item["session_id"] for item in client.get("/api/sessions").json()["sessions"]}
        assert {first["session_id"], second["session_id"]} <= ids
        assert client.get("/api/sessions?limit=1000").status_code == 422
        assert client.delete(f"/api/session/{second['session_id']}").json()["dropped"]
        assert client.get(f"/api/session/{first['session_id']}/memory").json()["long_term"]["turns"] == 1


def test_legacy_writer_advances_hot_revision_before_new_writer_saves():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client)
    pending = store.get("mixed")
    pending.record(turn())
    legacy = LayeredSession.decode(pending.encode(), "mixed")
    legacy.record(replace(turn(), question="旧进程写入"))
    client.set(store.key("mixed"), legacy.encode(2))
    with pytest.raises(MemoryConflict):
        pending.record(replace(turn(), question="冲突的写入"))
    restored = store.get("mixed")
    assert restored.turns[-1].question == "旧进程写入"
    restored.record(replace(turn(), question="重新读取后重试"))
    assert store.get("mixed").revision == 3
    assert client.hlen(store.history_key("mixed")) == 3


@pytest.mark.parametrize("durable_only", [False, True])
def test_migration_repairs_missing_directory_members(durable_only):
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client)
    old = LayeredSession("orphan")
    old.record(turn())
    key = store.durable_key("orphan") if durable_only else store.key("orphan")
    client.set(key, old.encode(1))
    store.retain_existing()
    assert [row["session_id"] for row in store.list_sessions()] == ["orphan"]
