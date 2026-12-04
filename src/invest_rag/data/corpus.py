"""统一读取核验摘录和全文档案，复用已抽取的 PDF 页面，不重新下载或解析。"""

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from invest_rag.core.models import Chunk
from invest_rag.data.chunking import Chunking, split_spans
from invest_rag.data.documents import load_chunks, read_document
from invest_rag.data.manifest import REQUIRED, digest, validate_metadata


@dataclass
class SourcePage:
    metadata: dict
    page: int | None
    text: str


def archive_pages(path):
    if not Path(path).is_file():
        raise ValueError("全文档案不存在，请先采集财报")
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        reports = {}
        for row in db.execute("SELECT * FROM reports ORDER BY id"):
            meta = {"doc_id": row["id"], "company": row["company"], "period": row["period"],
                    "title": row["title"], "source_url": row["source_url"], "doc_type": "年报",
                    "source_file": row["path"], "fetched_at": row["fetched_at"]}
            reports[row["id"]] = validate_metadata(meta, row["id"])
        pages = [SourcePage(reports[row["report_id"]], int(row["page"]), row["text"])
                 for row in db.execute("SELECT report_id,page,text FROM pages ORDER BY rowid")]
    if not reports or set(reports) != {p.metadata["doc_id"] for p in pages}:
        raise ValueError("全文档案有报告缺少可用文本页")
    return pages


def page_chunks(pages, spec, tokenizer=None):
    for page in pages:
        meta = page.metadata
        for start, end, section in split_spans(page.text, spec, tokenizer):
            content = page.text[start:end]
            identity = digest(f"{meta['doc_id']}:{page.page}:{start}:{end}:{content}")[:24]
            yield Chunk(id=identity, text=content, page=page.page, start=start, end=end, section=section,
                        parent_text=page.text, source_file=meta["source_file"],
                        **{key: meta[key] for key in REQUIRED},
                        **{key: meta[key] for key in ["source_type", "fetched_at"] if key in meta})


def chunk_spec(settings):
    return Chunking(settings.chunk_method, settings.chunk_size, settings.overlap)


def load_corpus(settings, tokenizer=None):
    spec = chunk_spec(settings)
    if settings.archive_path is None and spec.method == "paragraph_chars":
        return load_chunks(settings.corpus_dir, spec.size, spec.overlap)
    pages = archive_pages(settings.archive_path) if settings.archive_path is not None else []
    covered = {(p.metadata["company"], p.metadata["period"]) for p in pages}
    legacy: list[SourcePage] = []
    for path in sorted(settings.corpus_dir.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        meta, texts = read_document(path)
        if (meta["company"], meta["period"]) not in covered:
            legacy.extend(SourcePage({**meta, "source_file": str(path.relative_to(settings.corpus_dir))}, page, text)
                          for page, text in texts)
    chunks = list(page_chunks([*legacy, *pages], spec, tokenizer))
    if not chunks:
        raise ValueError("语料为空")
    return chunks


def source_fingerprint(settings):
    """原始页面/元数据的流式摘要，启动时无需重新分块或编码全部文本。"""
    state = hashlib.sha256()

    def add(value):
        data = value if isinstance(value, bytes) else value.encode("utf-8")
        state.update(len(data).to_bytes(8, "big"))
        state.update(data)

    for path in sorted(settings.corpus_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf", ".json"}:
            add(str(path.relative_to(settings.corpus_dir)))
            add(path.read_bytes())
    if settings.archive_path is not None:
        with sqlite3.connect(Path(settings.archive_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
            db.execute("BEGIN")
            for row in db.execute("SELECT * FROM reports ORDER BY id"):
                add(json.dumps(tuple(row), ensure_ascii=False))
            for identity, page, text in db.execute("SELECT report_id,page,text FROM pages ORDER BY rowid"):
                add(identity)
                add(str(page))
                add(text)
    return state.hexdigest()
