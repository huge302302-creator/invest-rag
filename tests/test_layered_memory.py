from dataclasses import replace

import fakeredis
import pytest

from invest_rag.memory.layered import (
    MAX_ARCHIVE,
    MAX_CONTEXT,
    MAX_SUMMARY,
    LayeredSession,
    LayeredSessionStore,
)
from invest_rag.memory.persistence import MemoryConflict, MemoryStoreError, RedisSessionStore
from invest_rag.memory.session import Turn


def turn(index=1):
    return Turn(index, "贵州茅台2024年营业收入", "贵州茅台2024年营业收入", ["贵州茅台"], ["2024"],
                "answered", "FILTER", ["贵州茅台·2024"], "报告原文")


def test_three_layers_bound_history_and_compress_each_turn_only_once():
    session = LayeredSession("test")
    for i in range(100):
        session.record(turn(i + 1))
    assert session.total_turns == 100 and len(session.turns) == 4
    assert len(session.archive) == MAX_ARCHIVE and len(session.summary) <= MAX_SUMMARY
    assert session.compacted_chars == sum(turn().chars() for _ in range(96))
    question, info = session.resolve("它的研发投入呢？", ["贵州茅台"])
    assert "贵州茅台2024年" in question and info["turn"] == 101
    assert len(session.context_block()) <= MAX_CONTEXT and "不能作为当前财务证据" in session.context_block()
    restored = LayeredSession.decode(session.encode(), "test")
    assert restored.stats() == session.stats() and restored.resolve("2023年呢？", ["贵州茅台"])[0] == session.resolve("2023年呢？", ["贵州茅台"])[0]


def test_refused_turns_never_enter_episodic_recall_and_corrupt_snapshot_fails():
    session = LayeredSession("test")
    for i in range(10):
        session.record(replace(turn(), status="injection_refusal"))
    assert session.archive == []
    with pytest.raises(ValueError):
        LayeredSession.decode(session.encode(), "another")
    with pytest.raises(ValueError):
        LayeredSession.decode('{"version":99}', "test")


def test_in_memory_layered_store_isolated_and_bounded():
    store = LayeredSessionStore(limit=2)
    a = store.get("a")
    a.record(turn())
    b = store.get("b")
    assert b.total_turns == 0 and store.inspect("missing") is None
    store.get("c")
    assert store.inspect("a") is None and store.drop("b")


def test_redis_restart_ttl_revision_conflict_and_namespace_isolation():
    server = fakeredis.FakeServer()
    def client():
        return fakeredis.FakeRedis(server=server, decode_responses=True)
    one = RedisSessionStore(client=client(), ttl=60, limit=2)
    first = one.get("a")
    first.record(turn())
    two = RedisSessionStore(client=client(), ttl=60, limit=2)
    restored = two.get("a")
    assert restored.total_turns == 1 and restored.revision == 1
    assert 0 < two.inspect("a")["ttl_seconds"] <= 60
    restored.record(turn())
    with pytest.raises(MemoryConflict):
        first.record(turn())
    assert two.get("a").total_turns == 2
    other = RedisSessionStore(client=client(), namespace="other")
    other.get("a").record(turn())
    assert one.drop("a") and other.get("a").total_turns == 1
    one.get("b").record(turn())
    one.get("c").record(turn())
    one.get("d").record(turn())
    assert one.inspect("b") is not None  # 会话容量不再自动删除长期记忆。
    two.client.set(two.key("bad"), '{"version":99}')
    with pytest.raises(MemoryStoreError):
        two.get("bad")


def test_expired_working_snapshot_restores_durable_memory_and_explicit_delete_rejects_stale_writer():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(client=client)
    session = store.get("a")
    session.record(turn())
    client.delete(store.key("a"))
    assert store.get("a").total_turns == 1
    session.record(turn())
    store.drop("a")
    with pytest.raises(MemoryConflict):
        session.record(turn())
    assert not client.exists(store.key("a"))


def test_large_episodes_stay_within_serialized_storage_budget():
    session = LayeredSession("long")
    for _ in range(60):
        session.record(replace(turn(), question="问" * 1000, resolved_question="题" * 1000))
    assert len(session.encode().encode("utf-8")) < 150_000
    assert len(session.archive) < MAX_ARCHIVE and len(session.context_block()) <= MAX_CONTEXT


def test_api_restores_redis_memory_after_lifespan_restart(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from test_pipeline import LocalEncoder, write_doc

    from invest_rag.core.config import Settings
    from invest_rag.core.pipeline import RAGService
    from invest_rag.indexing.store import IndexStore
    from invest_rag.interfaces import api

    write_doc(tmp_path, body="营业收入100亿元，研发投入20亿元。")
    settings = replace(Settings(), corpus_dir=tmp_path, dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    store = IndexStore.build(settings, encoder, persist=False)
    server = fakeredis.FakeServer()
    monkeypatch.setattr(api, "load_service", lambda: RAGService(store, encoder, settings))
    monkeypatch.setattr(api, "make_session_store", lambda: RedisSessionStore(
        client=fakeredis.FakeRedis(server=server, decode_responses=True)))
    with TestClient(api.app) as client:
        first = client.post("/api/ask", json={"question": "甲公司2024年营业收入"}).json()
        sid = first["session_id"]
        assert first["status"] == "answered"
    with TestClient(api.app) as client:
        second = client.post("/api/ask", json={"question": "它的研发投入呢？", "session_id": sid}).json()
        assert second["status"] == "answered" and second["trace"]["memory"]["inherited"]["company"] == ["甲公司"]
        memory = client.get(f"/api/session/{sid}/memory").json()
        assert memory["backend"] == "redis" and memory["stats"]["turns"] == 2
        assert client.delete(f"/api/session/{sid}").json()["dropped"]
