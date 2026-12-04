"""隔离本机启用状态；真实模型、全文档案与 Redis 由独立实机脚本显式验收。"""

import pytest


@pytest.fixture(autouse=True)
def isolated_runtime_backends(monkeypatch):
    monkeypatch.setenv("RAG_MEMORY_BACKEND", "legacy")
    monkeypatch.setenv("RAG_RETRIEVAL_CACHE_ENABLED", "false")
    monkeypatch.setenv("RAG_ENABLE_LLM", "false")
    monkeypatch.setenv("RAG_ENABLE_AGENT_LOOP", "false")
    monkeypatch.setenv("RAG_ENABLE_WEB", "false")
    monkeypatch.setenv("RAG_VECTOR_INCLUDE_ARCHIVE", "false")
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "torch")
    monkeypatch.setenv("RAG_EMBEDDING_BATCH_SIZE", "24")
    monkeypatch.setenv("RAG_CHUNK_METHOD", "paragraph_chars")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "500")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "100")
