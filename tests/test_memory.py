"""P1-B 会话记忆：预算滑窗、指代消解、压缩后仍可定位主体、上下文进入 LLM 输入、API 会话往返。"""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import Settings
from invest_rag.core.pipeline import RAGService
from invest_rag.indexing.store import IndexStore
from invest_rag.memory.budget import Budget
from invest_rag.memory.session import Session, SessionStore, Turn


@pytest.fixture
def built(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_doc(corpus)
    write_doc(corpus, "b", "乙公司", "2023", "营业收入为900亿元，研发投入80亿元。")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=tmp_path / "index", cache_dir=tmp_path / "cache", dense_threshold=0, coverage_threshold=0)
    encoder = LocalEncoder()
    return RAGService(IndexStore.build(settings, encoder, persist=False), encoder, settings)


def turn(i, company, answer="x" * 100):
    return Turn(i, f"问题{i}", f"{company}问题{i}", [company] if company else [], ["2024"] if company else [], "answered", "FACTUAL", answer_head=answer)


def test_budget_keeps_recent_turns_and_overflows_old_ones():
    kept, overflow = Budget(max_chars=300, keep_last=3).split([turn(i, "甲") for i in range(1, 7)])
    assert [t.index for t in kept] == [5, 6] and [t.index for t in overflow] == [1, 2, 3, 4]
    kept, overflow = Budget(max_chars=250, keep_last=1).split([turn(1, "甲", "y" * 400)])
    assert [t.index for t in kept] == [1] and overflow == []  # 至少保留最近一轮，即使超预算
    with pytest.raises(ValueError):
        Budget(max_chars=10)


def test_pronoun_followup_inherits_subject(built):
    session = Session()
    first = built.ask("甲公司2024年营业收入是多少", session=session)
    assert first.trace["memory"]["inherited"] == {"company": [], "period": []}
    second = built.ask("它的研发投入呢", session=session)
    memory = second.trace["memory"]
    assert memory["resolved_question"] == "甲公司2024年研发投入呢"
    assert memory["inherited"] == {"company": ["甲公司"], "period": ["2024"]}
    assert second.status == "answered" and {s["chunk"]["doc_id"] for s in second.sources} == {"a"}
    assert second.question == "它的研发投入呢" and "已按上文补全主体：甲公司·2024" in second.reason
    assert memory["session"]["turns"] == 2 and memory["session"]["in_window"] == 2


def test_period_only_followup_inherits_company_and_intent(built):
    session = Session()
    built.ask("乙公司营业收入是多少", session=session)
    second = built.ask("2023年呢", session=session)
    memory = second.trace["memory"]
    assert memory["resolved_question"] == "乙公司2023年营业收入是多少" and memory["carried_intent"] == "营业收入是多少"
    assert memory["inherited"] == {"company": ["乙公司"], "period": []}
    assert {s["chunk"]["doc_id"] for s in second.sources} == {"b"}


def test_unknown_subject_is_remembered_so_followups_keep_refusing(built):
    session = Session()
    first = built.ask("丁公司2024年的营业收入是多少", session=session)
    assert first.status == "insufficient_evidence"
    second = built.ask("那净利润呢", session=session)
    assert second.trace["memory"]["resolved_question"] == "丁公司2024年那净利润呢"
    # 未入库主体的追问必须继续拒答，不能换成已入库公司来回答。
    assert second.status == "insufficient_evidence" and second.sources == []


def test_explicit_subject_and_fresh_session_do_not_inherit(built):
    session = Session()
    built.ask("甲公司2024年营业收入是多少", session=session)
    other = built.ask("乙公司2023年营业收入是多少", session=session)
    assert other.trace["memory"]["inherited"] == {"company": [], "period": []}
    fresh = built.ask("研发投入呢")
    assert "memory" not in fresh.trace
    assert fresh.trace["filters"].get("company") is None


def test_compaction_keeps_entities_resolvable_and_summary_in_context(built):
    session = Session(budget=Budget(max_chars=250, keep_last=1))
    for i in range(5):
        built.ask("甲公司2024年营业收入是多少", session=session)
    stats = session.stats()
    assert stats["turns"] == 5 and stats["compactions"] >= 3 and stats["in_window"] == 1
    assert "T1" in session.summary and "甲公司" in session.summary
    late = built.ask("它的研发投入呢", session=session)
    assert late.trace["memory"]["resolved_question"] == "甲公司2024年研发投入呢" and late.status == "answered"
    block = session.context_block()
    assert "更早轮次摘要" in block and "最近几轮" in block and "T5" in block


def test_conversation_block_enters_llm_payload(built, monkeypatch):
    import openai

    session = Session()
    built.ask("甲公司2024年营业收入是多少", session=session)
    captured = []
    payload = json.dumps({"evidence": [{"source": 1, "quote": "研发投入20亿元"}]}, ensure_ascii=False)

    def create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=payload))])

    monkeypatch.setenv("RAG_LLM_API_KEY", "k")
    monkeypatch.setenv("RAG_LLM_MODEL", "m")
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    result = built.ask("它的研发投入呢", session=session, enable_llm=True)
    selection = next(call for call in captured if "conversation" in json.loads(call["messages"][1]["content"]))
    sent = json.loads(selection["messages"][1]["content"])
    assert result.mode == "llm_extractive"
    assert "甲公司2024年营业收入是多少" in sent["conversation"] and sent["question"] == "甲公司2024年研发投入呢"
    assert "对话历史" in selection["messages"][0]["content"]


def test_session_store_round_trip_limit_and_drop():
    store = SessionStore(limit=2)
    a = store.get("abc123")
    assert a.id == "abc123" and store.get("abc123") is a
    store.get(None)
    store.get(None)
    assert len(store.sessions) == 2 and "abc123" not in store.sessions
    assert store.drop("zzz") is False


def test_api_returns_session_id_and_resolves_followup(built, monkeypatch):
    import invest_rag.interfaces.api as api

    monkeypatch.setattr(api, "load_service", lambda: built)
    with TestClient(api.app) as client:
        first = client.post("/api/ask", json={"question": "甲公司2024年营业收入是多少"}).json()
        assert first["session_id"] and first["status"] == "answered"
        second = client.post(
            "/api/ask", json={"question": "它的研发投入呢", "session_id": first["session_id"]}
        ).json()
        assert second["trace"]["memory"]["resolved_question"] == "甲公司2024年研发投入呢"
        assert second["trace"]["memory"]["session"]["turns"] == 2
        assert client.delete(f"/api/session/{first['session_id']}").json() == {"dropped": True}
        third = client.post("/api/ask", json={"question": "它的研发投入呢", "session_id": first["session_id"]}).json()
        assert third["trace"]["memory"]["session"]["turns"] == 1  # 旧会话已删，重新开始


def test_direct_turn_has_no_subject_to_inherit(built):
    session = Session()
    built.ask("什么是ROE", session=session)
    result = built.ask("那毛利率呢", session=session)
    assert result.trace["memory"]["inherited"] == {"company": [], "period": []}
    assert result.trace["memory"]["resolved_question"] == "那毛利率呢"


def test_session_keeps_whole_filter_values_and_accepts_scope_changes(built):
    session = Session()
    built.ask("营业收入是多少", {"company": "甲公司", "period": "2024"}, session=session)
    assert session.last_entities() == (["甲公司"], ["2024"])
    followup = built.ask("它的研发投入呢", session=session)
    assert followup.trace["memory"]["resolved_question"] == "甲公司2024年研发投入呢"
    answer = built.ask("研发投入是多少", {"company": "乙公司", "period": "2023"}, session=session)
    assert answer.status == "answered" and session.last_entities() == (["乙公司"], ["2023"])


def test_legacy_summary_counts_each_evicted_turn_once():
    session = Session(budget=Budget(max_chars=250, keep_last=1))
    for i in range(1, 9):
        session.record(turn(i, "甲"))
    assert session.summary.count("- T1 ") == 1
    assert session.compacted_chars == sum(t.chars() for t in session.turns[:-1])
