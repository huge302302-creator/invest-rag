from contextlib import asynccontextmanager
import os
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal

from .cli import load_service
from .config import ROOT
from .session import SessionStore


@asynccontextmanager
async def lifespan(app):
    app.state.service = load_service()
    app.state.lock = threading.Lock()
    app.state.sessions = SessionStore()
    yield


app = FastAPI(title="知衡 · 投资信息助手", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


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
    return {"status": "ok", "index": request.app.state.service.store.manifest}


@app.delete("/api/session/{session_id}")
def reset_session(session_id: str, request: Request):
    return {"dropped": request.app.state.sessions.drop(session_id)}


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
    return {
        "companies": sorted({c.company for c in chunks}),
        "periods": sorted({c.period for c in chunks}),
        "doc_types": sorted({c.doc_type for c in chunks}),
        "documents": list(documents.values()),
        "chunks": len(chunks),
        "llm_enabled": os.getenv("RAG_ENABLE_LLM", "false").lower() == "true",
    }


@app.post("/api/ask")
def ask(query: Query, request: Request):
    # 只接受本地界面的写请求；默认不监听公网，也不开放跨域。
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
        raise HTTPException(status_code=403, detail="请从本地项目界面发起请求")
    if not request.app.state.lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="正在处理另一条问题，请稍后再试")
    try:
        filters = {
            k: v
            for k, v in {"company": query.company, "period": query.period, "doc_type": query.doc_type}.items()
            if v
        }
        # 总是分配会话并把 id 返回给界面；界面“新问题”时 DELETE 该会话。
        session = request.app.state.sessions.get(query.session_id)
        result = request.app.state.service.ask(
            query.question,
            filters,
            strategy=query.strategy,
            enable_llm=os.getenv("RAG_ENABLE_LLM", "false").lower() == "true",
            session=session,
        ).to_dict()
        result["session_id"] = session.id if session else None
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        request.app.state.lock.release()
