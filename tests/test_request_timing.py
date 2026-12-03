import json
import logging
import time

import pytest
from test_multi_agent import FakePlanner, values
from test_multi_agent import service as service

from invest_rag.core.agent_runner import IsolatedAgentRunner
from invest_rag.core.models import Answer
from invest_rag.core.multi_agent import MultiToolWorkflow


@pytest.mark.parametrize("mode", ["multi", "crag"])
def test_personnel_question_without_year_requests_period_before_planning(service, mode):
    from invest_rag.core.corrective import CorrectiveWorkflow

    planner = FakePlanner([])  # 任何模型规划调用都会失败。
    planner.grades = {}
    workflow = CorrectiveWorkflow(service, planner) if mode == "crag" else MultiToolWorkflow(service, planner)
    result = workflow.graph.invoke(values(service, "甲公司董事长是谁", None))["result"]
    assert result.status == "insufficient_evidence" and "报告年度" in result.reason
    assert result.trace["gate_reason"] == "report_period_required" and result.trace["tools"] == []


def test_explicit_report_year_is_preserved_for_personnel_question(service):
    state = values(service, "甲公司2024年年报中的董事长是谁", None)
    output = MultiToolWorkflow(service, FakePlanner([])).prepare(state)
    assert output["effective"]["period"] == ["2024"] and "result" not in output


def ready_worker(connection, settings):
    connection.send({"worker_ready": True})
    try:
        while True:
            request = connection.recv()
            if request is None:
                return
            time.sleep(.03)
            connection.send(Answer(request["question"], "测试结果", "answered", "extractive", "测试",
                                   trace={"latency_ms": 1.0, "trace_id": request["trace_id"]}))
    finally:
        connection.close()


def test_warmup_has_no_question_and_request_wall_time_includes_ipc(service, monkeypatch):
    monkeypatch.setenv("RAG_LLM_API_KEY", "test")
    monkeypatch.setenv("RAG_LLM_MODEL", "test")
    runner = IsolatedAgentRunner(service, worker_target=ready_worker)
    try:
        assert runner.warmup()["ready"] and runner.ready
        result = runner.ask("甲公司2024年营业收入", None, "hybrid", "rrf", True, True, None, "")
        assert result.trace["agent_runtime"]["worker_reused"]
        assert result.trace["latency_ms"] >= 30 and result.trace["workflow_ms"] == 1
    finally:
        runner.close()


def test_request_log_records_timing_without_question_or_evidence(service, monkeypatch, caplog):
    from fastapi.testclient import TestClient

    from invest_rag.interfaces import api
    from invest_rag.memory.session import SessionStore

    monkeypatch.setattr(api, "load_service", lambda: service)
    monkeypatch.setattr(api, "make_session_store", SessionStore)
    with caplog.at_level(logging.INFO, logger="uvicorn.error"), TestClient(api.app) as client:
        result = client.post("/api/ask", json={"question": "甲公司2024年营业收入"}).json()
    message = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("request_timing "))
    data = json.loads(message.removeprefix("request_timing "))
    assert data["handler_ms"] >= data["memory_load_ms"] >= 0
    assert result["trace"]["latency_ms"] == data["handler_ms"]
    assert "甲公司" not in message and "100亿元" not in message and "sources" not in data
