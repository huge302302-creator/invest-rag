"""对外响应契约：answer / citations / strategy / gate_reason / trace_id（其余字段为补充，不替代这五项）。"""

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    citation: int
    doc_id: str
    chunk_id: str = Field(alias="id")
    company: str
    period: str
    doc_type: str
    title: str
    section: str
    page: int | None
    source_url: str
    source_file: str
    start: int
    end: int
    excerpt: str
    dense_score: float
    bm25_score: float
    coverage: float
    rerank_score: float | None = None
    source_type: Literal["report", "web", "quote"] = "report"
    fetched_at: str | None = None

    model_config = {"populate_by_name": True}


class AnswerResponse(BaseModel):
    question: str
    answer: str
    status: str
    mode: str
    strategy: str
    gate_reason: str
    trace_id: str
    citations: list[Citation]
    reason: str
    session_id: str | None = None
    trace: dict = Field(default_factory=dict, description="完整决策路径，用于排查；不向前端隐藏任何步骤")

    @classmethod
    def from_answer(cls, answer, session_id=None):
        citations = []
        for source in answer.sources:
            chunk = source["chunk"]
            citations.append(
                Citation(
                    citation=source["citation"],
                    doc_id=chunk["doc_id"],
                    id=chunk["id"],
                    company=chunk["company"],
                    period=chunk["period"],
                    doc_type=chunk["doc_type"],
                    title=chunk["title"],
                    section=chunk["section"],
                    page=chunk["page"],
                    source_url=chunk["source_url"],
                    source_file=chunk["source_file"],
                    start=chunk["start"],
                    end=chunk["end"],
                    excerpt=source["excerpt"],
                    dense_score=source["dense_score"],
                    bm25_score=source["bm25_score"],
                    coverage=source["coverage"],
                    rerank_score=source.get("rerank_score"),
                    source_type=chunk.get("source_type", "report"),
                    fetched_at=chunk.get("fetched_at"),
                )
            )
        return cls(
            question=answer.question,
            answer=answer.answer,
            status=answer.status,
            mode=answer.mode,
            strategy=answer.trace.get("strategy", ""),
            gate_reason=answer.trace.get("gate_reason", ""),
            trace_id=answer.trace.get("trace_id", ""),
            citations=citations,
            reason=answer.reason,
            session_id=session_id,
            trace=answer.trace,
        )
