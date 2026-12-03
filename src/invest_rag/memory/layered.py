"""有界三层会话记忆：近期原轮次、较早摘要、可召回的已回答事件。"""

from collections.abc import Callable
from dataclasses import asdict, replace

from pydantic import BaseModel, ConfigDict, Field

from invest_rag.memory.budget import Budget
from invest_rag.memory.compact import compact
from invest_rag.memory.session import Session, SessionStore, Turn
from invest_rag.retrieval.lexical import tokens

MAX_SUMMARY = 1500
MAX_ARCHIVE = 32
MAX_ARCHIVE_CHARS = 12_000
MAX_CONTEXT = 5000
MAX_PAYLOAD = 150_000


class StoredTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int = Field(ge=1)
    question: str = Field(max_length=1000)
    resolved_question: str = Field(max_length=4000)
    companies: list[str] = Field(max_length=16)
    periods: list[str] = Field(max_length=16)
    status: str = Field(max_length=50)
    strategy: str = Field(max_length=50)
    citations: list[str] = Field(max_length=30)
    answer_head: str = Field(max_length=120)


class MemorySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: int = Field(default=1, ge=1, le=1)
    session_id: str = Field(pattern=r"^[A-Za-z0-9]{1,32}$")
    revision: int = Field(ge=0)
    total_turns: int = Field(ge=0)
    turns: list[StoredTurn] = Field(max_length=4)
    summary: str = Field(max_length=MAX_SUMMARY)
    archive: list[StoredTurn] = Field(max_length=MAX_ARCHIVE)
    compactions: int = Field(ge=0)
    compacted_chars: int = Field(ge=0)


class LayeredSession(Session):
    def __init__(self, session_id=None, on_record=None):
        super().__init__(session_id, Budget(max_chars=1600, keep_last=4))
        self.archive: list[Turn] = []
        self.total_turns = 0
        self.revision = 0
        self.on_record = on_record
        self.recall_question = ""
        self.recall_archive: Callable[[str, int], list[Turn]] | None = None

    def resolve(self, question, known_companies=(), filters=None):
        resolved, info = super().resolve(question, known_companies, filters)
        self.recall_question = resolved
        info["turn"] = self.total_turns + 1
        info["layers"] = ["recent", "summary", "episodic"]
        return resolved, info

    def record(self, turn):
        previous = (list(self.turns), self.summary, list(self.archive), self.total_turns,
                    self.compacted_chars, self.compactions, self.revision)
        self.total_turns += 1
        self.turns.append(replace(turn, index=self.total_turns))
        kept, overflow = self.budget.split(self.turns)
        if overflow:
            self.summary = (self.summary + "\n" + compact(overflow))[-MAX_SUMMARY:]
            self.compacted_chars += sum(t.chars() for t in overflow)
            self.compactions += 1
            self.archive = (self.archive + [t for t in overflow if t.status == "answered" and t.citations])[-MAX_ARCHIVE:]
            while sum(len(t.question) + len(t.resolved_question) + len(t.answer_head) for t in self.archive) > MAX_ARCHIVE_CHARS:
                self.archive.pop(0)
        self.turns = kept  # 旧轮次只压缩一次，不在每轮重复累加。
        if self.on_record is not None:
            try:
                self.on_record(self)
            except Exception:
                (self.turns, self.summary, self.archive, self.total_turns,
                 self.compacted_chars, self.compactions, self.revision) = previous
                raise

    def recall(self, question, limit=2):
        terms = set(tokens(question))
        candidates = {t.index: t for t in self.archive}
        if self.recall_archive is not None:
            candidates.update({t.index: t for t in self.recall_archive(question, limit)})
        ranked = sorted(candidates.values(), key=lambda t: (len(terms & set(tokens(t.resolved_question))), t.index), reverse=True)
        return [t for t in ranked if terms & set(tokens(t.resolved_question))][:limit]

    def context_block(self):
        text = "最近几轮（仅用于理解指代）：\n" + "\n".join(
            f"- 用户：{t.resolved_question}\n  助手：{t.answer_head}" for t in self.window())
        if self.summary:
            text += "\n" + self.summary
        recalled = self.recall(self.recall_question)
        if recalled:
            text += "\n历史事件（仅帮助理解历史，不能作为当前财务证据）：\n"
            text += "\n".join(f"- T{t.index} {t.resolved_question[:200]}；来源标签：{'/'.join(t.citations)}" for t in recalled)
        return text[:MAX_CONTEXT]

    def stats(self):
        return {**super().stats(), "turns": self.total_turns,
                "compacted_turns": self.total_turns - len(self.turns), "revision": self.revision,
                "layers": {"recent": len(self.turns), "summary_chars": len(self.summary), "episodic": len(self.archive)}}

    def encode(self, revision=None):
        snapshot = MemorySnapshot(session_id=self.id, revision=self.revision if revision is None else revision,
            total_turns=self.total_turns, turns=[StoredTurn(**asdict(t)) for t in self.turns], summary=self.summary,
            archive=[StoredTurn(**asdict(t)) for t in self.archive], compactions=self.compactions,
            compacted_chars=self.compacted_chars)
        raw = snapshot.model_dump_json()
        if len(raw.encode("utf-8")) > MAX_PAYLOAD:
            raise ValueError("会话快照超出大小限制")
        return raw

    @classmethod
    def decode(cls, raw, expected_id, on_record=None):
        if len(raw.encode("utf-8") if isinstance(raw, str) else raw) > MAX_PAYLOAD:
            raise ValueError("会话快照超出大小限制")
        snapshot = MemorySnapshot.model_validate_json(raw)
        if snapshot.session_id != expected_id or any(t.index > snapshot.total_turns for t in [*snapshot.turns, *snapshot.archive]):
            raise ValueError("会话快照标识或轮次不匹配")
        session = cls(expected_id, on_record)
        session.turns = [Turn(**t.model_dump()) for t in snapshot.turns]
        session.archive = [Turn(**t.model_dump()) for t in snapshot.archive]
        for field in ["revision", "total_turns", "summary", "compactions", "compacted_chars"]:
            setattr(session, field, getattr(snapshot, field))
        return session


class LayeredSessionStore(SessionStore):
    backend = "layered"

    def get(self, session_id):
        if session_id and session_id in self.sessions:
            return self.sessions[session_id]
        valid = session_id if session_id and session_id.isascii() and session_id.isalnum() and len(session_id) <= 32 else None
        session = LayeredSession(valid)
        self.sessions[session.id] = session
        while len(self.sessions) > self.limit:
            self.sessions.pop(next(iter(self.sessions)))
        return session

    def inspect(self, session_id):
        session = self.sessions.get(session_id)
        return {"backend": self.backend, "session_id": session.id, "stats": session.stats()} if session else None
