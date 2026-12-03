"""单元测试不读取本机Redis后端；实机验收由独立脚本显式执行。"""

import pytest


@pytest.fixture(autouse=True)
def isolated_runtime_backends(monkeypatch):
    monkeypatch.setenv("RAG_MEMORY_BACKEND", "legacy")
    monkeypatch.setenv("RAG_RETRIEVAL_CACHE_ENABLED", "false")
