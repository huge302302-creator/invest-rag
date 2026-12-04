import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from invest_rag.core.budget import RequestBudget
from invest_rag.core.config import ROOT
from invest_rag.data.archive import ReportArchive
from invest_rag.generation.narrative import summarize
from invest_rag.interfaces.cli import load_service
from invest_rag.interfaces.schemas import AnswerResponse
from invest_rag.memory.persistence import MemoryConflict, MemoryStoreError, make_session_store

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    app.state.sessions = make_session_store()
    try:
        app.state.service = load_service()
        app.state.summary_slots = threading.BoundedSemaphore(2)
        app.state.archive = ReportArchive(ROOT / "data/report_archive/archive.sqlite")
        try:
            runner = app.state.service.agent_runner
            if runner is not None and os.getenv("RAG_AGENT_WARMUP", "true").lower() == "true":
                logger.info("agent_warmup %s", json.dumps(runner.warmup()))
            yield
        finally:
            try:
                app.state.archive.close()
            finally:
                app.state.service.close()
    finally:
        if hasattr(app.state.sessions, "close"):
            app.state.sessions.close()


app = FastAPI(title="菲比啾比 · 财报研究", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.exception_handler(MemoryStoreError)
async def memory_error(request, exc):
    return JSONResponse(status_code=409 if isinstance(exc, MemoryConflict) else 503,
                        content={"detail": str(exc)})


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    company: str | None = Field(default=None, max_length=100)
    period: str | None = Field(default=None, max_length=20)
    doc_type: str | None = Field(default=None, max_length=30)
    strategy: Literal["hybrid", "dense", "bm25"] = "hybrid"
    # 传入上一轮返回的 session_id 即开启多轮指代；不传则无状态。
    session_id: str | None = Field(default=None, max_length=32)


@app.get("/")


def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/health")
def health(request: Request):
    """实际后端：有无精排模型、LLM 是否配置、索引指纹。"""
    return {"status": "ok", "backend": request.app.state.service.health()}


@app.get("/api/metrics")
def metrics(request: Request):
    """进程内累计指标：拒答率、延迟分位、各路由策略与门控原因计数。"""
    return request.app.state.service.metrics.snapshot()


@app.get("/api/sessions")
def session_list(request: Request, offset: int = 0, limit: int = 50):
    store = request.app.state.sessions
    if not 0 <= offset <= 1_000_000 or not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="会话分页参数不合法")
    if hasattr(store, "list_sessions"):
        items = store.list_sessions(offset, limit)
    else:
        items = [{"session_id": s.id, "turns": s.stats()["turns"],
                  "last_question": s.turns[-1].question if s.turns else "历史会话"}
                 for s in reversed(list(store.sessions.values())) if s.turns][offset:offset + limit]
    return {"sessions": items, "offset": offset, "limit": limit}


@app.delete("/api/session/{session_id}")
def reset_session(session_id: str, request: Request):
    return {"dropped": request.app.state.sessions.drop(session_id)}


@app.get("/api/session/{session_id}/memory")
def memory_state(session_id: str, request: Request):
    store = request.app.state.sessions
    if hasattr(store, "inspect"):
        result = store.inspect(session_id)
    else:
        session = store.sessions.get(session_id)
        result = {"backend": "legacy", "session_id": session_id, "stats": session.stats()} if session else None
    if result is None:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")
    return result


@app.get("/api/corpus")
def corpus(request: Request):
    service = request.app.state.service
    chunks = service.store.chunks
    documents = {
        c.doc_id: {
            "doc_id": c.doc_id,
            "title": c.title,
            "company": c.company,
            "period": c.period,
            "doc_type": c.doc_type,
            "source_url": c.source_url,
            "page": c.page,
        }
        for c in chunks
    }
    archive = request.app.state.archive.catalog()
    for document in archive["documents"]:
        documents[document["doc_id"]] = {**documents.get(document["doc_id"], {}), **document}
    all_documents = list(documents.values())
    return {
        "companies": sorted({d["company"] for d in all_documents}),
        "periods": sorted({d["period"] for d in all_documents}, reverse=True),
        "doc_types": sorted({d["doc_type"] for d in all_documents}),
        "documents": list(documents.values()),
        "chunks": len(chunks),
        "archive_reports": len(archive["documents"]),
        "archive_pages": archive["pages"],
        "answer_companies": sorted({c.company for c in chunks}),
        "answer_periods": sorted({c.period for c in chunks}, reverse=True),
        "llm_enabled": os.getenv("RAG_ENABLE_LLM", "false").lower() == "true",
    }


class SearchQuery(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    company: str | None = Field(default=None, max_length=100)
    period: str | None = Field(default=None, max_length=20)
    limit: int = Field(default=20, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=10000)


@app.post("/api/search")
def search(query: SearchQuery, request: Request):
    started = perf_counter()
    if not query.question.strip():
        raise HTTPException(status_code=422, detail="请输入检索内容")
    result = request.app.state.archive.search(query.question, query.company, query.period, query.limit, query.offset)
    return {**result, "latency_ms": round((perf_counter() - started) * 1000, 1)}


def check_ui_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin or origin == f"{request.url.scheme}://{request.headers.get('host')}":
        return
    # Codespaces terminates HTTPS before forwarding to the local UI port.
    name = os.getenv("CODESPACE_NAME")
    domain = os.getenv("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN")
    if name and domain and origin == f"https://{name}-8765.{domain}":
        return
    raise HTTPException(status_code=403, detail="请从本项目界面发起请求")


@app.post("/api/ask")
def ask(query: Query, request: Request):
    started = perf_counter()
    check_ui_origin(request)
    # 检索/指标/缓存已改为线程安全或线程局部，问答入口不再串行化。
    try:
        filters = {
            k: v
            for k, v in {"company": query.company, "period": query.period, "doc_type": query.doc_type}.items()
            if v
        }
        memory_started = perf_counter()
        session = request.app.state.sessions.get(query.session_id)
        memory_load_ms = round((perf_counter() - memory_started) * 1000, 1)
        service = request.app.state.service
        result = service.ask(
            query.question,
            filters,
            strategy=query.strategy,
            enable_llm=os.getenv("RAG_ENABLE_LLM", "false").lower() == "true",
            session=session,
        )
        # 新建会话只切换ID；只有明确的DELETE请求才删除历史。
        handler_ms = round((perf_counter() - started) * 1000, 1)
        result.trace["workflow_ms"] = result.trace.get("workflow_ms", result.trace.get("latency_ms", 0))
        result.trace["latency_ms"] = handler_ms
        result.trace["http_timing"] = {"handler_ms": handler_ms, "memory_load_ms": memory_load_ms}
        logger.info("request_timing %s", json.dumps({"trace_id": result.trace.get("trace_id"),
            "status": result.status, "handler_ms": handler_ms, "memory_load_ms": memory_load_ms,
            "agent_runtime": result.trace.get("agent_runtime"), "workflow_ms": result.trace["workflow_ms"],
            "gate_reason": result.trace.get("gate_reason"), "error_type": result.trace.get("tool_error"),
            "failure_step": result.trace.get("failure_step"),
            "steps": [{"step": s["step"], "ms": s["ms"]} for s in result.trace.get("steps", [])],
            "llm_calls": [{k: call.get(k) for k in ["purpose", "latency_ms", "completed", "error_type"]}
                          for call in result.trace.get("agent", {}).get("budget", {}).get("llm_calls", [])]}))
        payload = AnswerResponse.from_answer(result, session.id).model_dump()
        if result.status == "capacity_exceeded":
            return JSONResponse(status_code=429, content={**payload, "detail": "问答服务繁忙，请稍后重试。"},
                                headers={"Retry-After": "1"})
        return payload
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/search/summary")
def search_summary(query: SearchQuery, request: Request):
    check_ui_origin(request)
    if not query.question.strip():
        raise HTTPException(status_code=422, detail="请输入检索内容")
    if os.getenv("RAG_ENABLE_LLM", "false").lower() != "true":
        return {"status": "disabled", "text": "", "notice": "AI 整理尚未启用，仍可查看原文。"}
    if not request.app.state.summary_slots.acquire(blocking=False):
        return {"status": "busy", "text": "", "notice": "AI 整理繁忙，已保留搜索结果。"}
    started = perf_counter()
    try:
        found = request.app.state.archive.search(query.question, query.company, query.period, min(query.limit, 5),
                                                 query.offset)
        if not found["results"]:
            return {"status": "empty", "text": "", "notice": "未找到可整理的原文。"}
        sources = [{**item, "citation": i} for i, item in enumerate(found["results"], query.offset + 1)]
        settings = replace(request.app.state.service.settings.agent_profile(),
                           agent_max_seconds=25, agent_max_tokens=18000)
        result = summarize(query.question, sources, RequestBudget(settings))
        logger.info("search_summary %s", json.dumps({"status": result["status"],
            "latency_ms": round((perf_counter() - started) * 1000, 1), "sources": len(sources),
            "error_type": result.get("error_type")}))
        return result
    finally:
        request.app.state.summary_slots.release()
