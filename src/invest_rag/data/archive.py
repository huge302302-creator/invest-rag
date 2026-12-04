"""公开财报全文档案。FTS 按 PDF 页索引，独占租用只读连接，读请求无需加载模型。"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, LifoQueue

from invest_rag.retrieval.financial import best_financial_row, intent
from invest_rag.retrieval.lexical import STOP, tokens

READ_CONNECTIONS = 4
FINANCIAL_CANDIDATES = 96


@dataclass
class _Reader:
    db: sqlite3.Connection
    version: int = -1
    catalog: dict = field(default_factory=dict)


class ReportArchive:
    def __init__(self, path):
        self.path = Path(path)
        # 本机实测 4 个查询槽比 8 个吞吐更高，避免多余线程争抢 SQLite/解释器资源。
        self._readers: LifoQueue[_Reader] = LifoQueue(maxsize=READ_CONNECTIONS)
        self._reader_slots = threading.BoundedSemaphore(READ_CONNECTIONS)
        self._pool_lock = threading.Lock()
        self._closed = False
        if self.path.exists():
            self.initialize()

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @contextmanager
    def _read(self):
        # 独占租用只读连接；跨线程复用但不并行操作同一个 SQLite 连接。
        with self._reader_slots:
            with self._pool_lock:
                if self._closed:
                    raise RuntimeError("财报档案已关闭")
                try:
                    reader = self._readers.get_nowait()
                except Empty:
                    db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                                         check_same_thread=False, timeout=10)
                    db.row_factory = sqlite3.Row
                    reader = _Reader(db)
            try:
                with reader.db:
                    reader.db.execute("BEGIN")
                    # data_version 属于当前连接，在读快照内检查，可感知其他进程的提交。
                    version = reader.db.execute("PRAGMA data_version").fetchone()[0]
                    if reader.version != version:
                        reader.catalog = self._catalog(reader.db)
                        reader.version = version
                    yield reader
            finally:
                with self._pool_lock:
                    if self._closed:
                        reader.db.close()
                    else:
                        self._readers.put_nowait(reader)

    def close(self):
        with self._pool_lock:
            self._closed = True
            while True:
                try:
                    self._readers.get_nowait().db.close()
                except Empty:
                    break

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS reports(
                    id TEXT PRIMARY KEY, company TEXT NOT NULL, period TEXT NOT NULL,
                    title TEXT NOT NULL, source_url TEXT NOT NULL, fetched_at TEXT NOT NULL,
                    sha256 TEXT NOT NULL, path TEXT NOT NULL, pages INTEGER NOT NULL,
                    indexed_pages INTEGER NOT NULL)""")
            db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(
                report_id, page UNINDEXED, text UNINDEXED, terms, tokenize='unicode61')""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(reports)")}
            if "indexed_pages" not in columns:
                db.execute("ALTER TABLE reports ADD COLUMN indexed_pages INTEGER NOT NULL DEFAULT 0")
                counts = db.execute("SELECT report_id,count(*) FROM pages GROUP BY report_id").fetchall()
                db.executemany("UPDATE reports SET indexed_pages=? WHERE id=?", [(row[1], row[0]) for row in counts])
            schema = db.execute("SELECT sql FROM sqlite_master WHERE name='pages'").fetchone()[0]
            if "report_id unindexed" in " ".join(schema.lower().split()):
                # 同一事务中重建倒排索引，保留页码、原文和 rowid；失败时原表仍可用。
                db.execute("""CREATE VIRTUAL TABLE pages_scoped USING fts5(
                    report_id, page UNINDEXED, text UNINDEXED, terms, tokenize='unicode61')""")
                db.execute("INSERT INTO pages_scoped(rowid,report_id,page,text,terms) "
                           "SELECT rowid,report_id,page,text,terms FROM pages")
                db.execute("DROP TABLE pages")
                db.execute("ALTER TABLE pages_scoped RENAME TO pages")

    def contains(self, company, period):
        if not self.path.exists():
            return False
        with self.connect() as db:
            return db.execute("SELECT 1 FROM reports WHERE company=? AND period=?",
                              (company, period)).fetchone() is not None

    def ingest(self, document):
        identity = document["sha256"] + ":" + document["company"] + ":" + document["period"]
        rows = [(identity, page, text, " ".join(tokens(text))) for page, text in document["pages"] if text.strip()]
        if not rows:
            raise ValueError("报告无可索引文本")
        with self.connect() as db:
            db.execute("DELETE FROM pages WHERE report_id=?", (identity,))
            db.execute("INSERT OR REPLACE INTO reports VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (identity, document["company"], document["period"], document["title"],
                        document["source_url"], document["fetched_at"], document["sha256"],
                        str(document["path"]), len(document["pages"]), len(rows)))
            db.executemany("INSERT INTO pages(report_id,page,text,terms) VALUES(?,?,?,?)", rows)

    def catalog(self):
        if not self.path.exists():
            return {"documents": [], "pages": 0}
        with self.connect() as db:
            return self._catalog(db)

    @staticmethod
    def _catalog(db):
        rows = db.execute("SELECT id AS doc_id,company,period,title,source_url,pages,fetched_at,indexed_pages "
                          "FROM reports ORDER BY period DESC,company").fetchall()
        return {"documents": [{**dict(row), "doc_type": "年报", "page": 1} for row in rows],
                "pages": sum(row["indexed_pages"] for row in rows)}

    def search(self, question, company=None, period=None, limit=20, offset=0):
        if not self.path.exists():
            return {"results": [], "total": 0, "available": False}
        if not 1 <= limit <= 50 or not 0 <= offset <= 10000:
            raise ValueError("分页参数超出范围")
        with self._read() as reader:
            return self._search(reader.db, reader.catalog, question, company, period, limit, offset)

    def _search(self, db, catalog, question, company, period, limit, offset):
        from invest_rag.retrieval.lexical import mentioned_companies, mentioned_periods

        companies = sorted({row["company"] for row in catalog["documents"]})
        named = mentioned_companies(question, companies)
        years = mentioned_periods(question)
        subjects = [company] if company else named
        periods = [period] if period else years
        if company and named and company not in named or period and years and period not in years:
            return {"results": [], "total": 0, "available": True}
        text = question
        for value in sorted([*companies, *named, *years], key=len, reverse=True):
            text = text.replace(value, " ")
        terms = list(dict.fromkeys(t for t in tokens(text) if t not in STOP and t not in {"请问", "查询", "财报"}
                                   and len(t) > 1))
        if not terms and not subjects and not periods:
            return {"results": [], "total": 0, "available": True}
        documents = {row["doc_id"]: row for row in catalog["documents"]
                     if (not subjects or row["company"] in subjects) and (not periods or row["period"] in periods)}
        if not documents:
            return {"results": [], "total": 0, "available": True}

        def phrases(values):
            return " OR ".join('"' + value.replace('"', '""') + '"' for value in values)

        expressions = ["terms : (" + phrases(terms) + ")"] if terms else []
        if subjects or periods:
            expressions.append("report_id : (" + phrases(documents) + ")")
        clauses, parameters = ["pages MATCH ?"], [" AND ".join(expressions)]
        if subjects or periods:
            # MATCH 负责缩小倒排候选；精确 ID 校验避免分词规范化导致范围串用。
            clauses.append("report_id IN (" + ",".join("?" for _ in documents) + ")")
            parameters.extend(documents)
        if not terms:
            clauses.append("page=1")
        where = " AND ".join(clauses)
        total = db.execute("SELECT count(*) FROM pages WHERE " + where, parameters).fetchone()[0]
        ranked_sql = ("SELECT report_id,page,text FROM pages WHERE " + where +
                      " AND rank MATCH 'bm25(0,0,0,1)' ORDER BY rank LIMIT ? OFFSET ?")
        requested = intent(question)
        anchors = {}
        if requested and (subjects or periods) and offset < FINANCIAL_CANDIDATES:
            # 同一固定候选前缀用于所有分页；其后的结果保持 FTS 原序。
            rows = db.execute(ranked_sql, [*parameters, max(FINANCIAL_CANDIDATES, offset + limit), 0]).fetchall()
            prefix = rows[:FINANCIAL_CANDIDATES]
            for row in prefix:
                anchors[row["report_id"], row["page"]] = best_financial_row(row["text"], requested, question)
            prefix.sort(key=lambda r: -anchors[r["report_id"], r["page"]][0])
            if len(subjects) > 1 or len(periods) > 1:
                first: dict[tuple[str, str], tuple[str, int]] = {}
                for r in prefix:
                    if anchors[r["report_id"], r["page"]][0]:
                        meta = documents[r["report_id"]]
                        key = (meta["company"] if len(subjects) > 1 else "", meta["period"] if len(periods) > 1 else "")
                        first.setdefault(key, (r["report_id"], r["page"]))
                leaders = set(first.values())
                prefix.sort(key=lambda r: (r["report_id"], r["page"]) not in leaders)
            rows = (prefix + rows[FINANCIAL_CANDIDATES:])[offset:offset + limit]
        else:
            rows = db.execute(ranked_sql, [*parameters, limit, offset]).fetchall()
        results = []
        for row in rows:
            content = row["text"]
            positions = [content.find(term) for term in terms if term in content]
            center = min(positions) if positions else 0
            priority, row_position = anchors.get((row["report_id"], row["page"]), (0, 0))
            start = max(0, (row_position if priority else center) - 100)
            metadata = documents[row["report_id"]]
            results.append({k: metadata[k] for k in ("company", "period", "title", "source_url", "fetched_at")})
            results[-1]["page"] = row["page"]
            results[-1]["excerpt"] = content[start:start + 700]
        return {"results": results, "total": total, "available": True}

    def export_manifest(self, path):
        Path(path).write_text(json.dumps(self.catalog(), ensure_ascii=False, indent=2), encoding="utf-8")
