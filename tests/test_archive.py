from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from invest_rag.data.archive import ReportArchive
from invest_rag.data.online import utc_now


@pytest.fixture
def archive(tmp_path):
    store = ReportArchive(tmp_path / "archive.sqlite")
    store.initialize()
    for company, year, amount in [("甲公司", "2025", "120"), ("甲公司", "2024", "100"), ("乙公司", "2025", "80")]:
        store.ingest({"sha256": company + year, "company": company, "period": year,
                      "title": company + year + "年年度报告", "source_url": "https://example.org/" + company + year,
                      "fetched_at": utc_now(), "path": str(tmp_path / "report.pdf"),
                      "pages": [(1, "公司介绍"), (2, "营业收入为" + amount + "亿元。研发投入10亿元。"),
                                (3, "经营活动产生的现金流量净额50亿元。")]})
    yield store
    store.close()


def test_search_scope_pages_and_idempotent_import(archive, tmp_path):
    found = archive.search("甲公司2025年营业收入")
    assert found["total"] == 1
    row = found["results"][0]
    assert row["page"] == 2 and row["period"] == "2025" and "120" in row["excerpt"]
    assert not archive.search("不存在公司2025年营业收入")["results"]
    assert not archive.search("甲公司2025年营业收入", company="乙公司")["results"]
    assert archive.search("甲公司")["total"] == 2
    assert len(archive.catalog()["documents"]) == 3
    archive.ingest({"sha256": "甲公司2025", "company": "甲公司", "period": "2025",
                    "title": "更新的标题", "source_url": row["source_url"], "fetched_at": utc_now(),
                    "path": str(tmp_path / "report.pdf"), "pages": [(2, "营业收入为120亿元。")]})
    assert archive.search("甲公司2025年营业收入")["total"] == 1


def test_literal_query_and_pagination(archive):
    first = archive.search('营业收入 " OR *', limit=1)
    assert first["total"] == 3 and len(first["results"]) == 1
    second = archive.search("营业收入", limit=1, offset=1)
    assert second["results"][0]["company"] != first["results"][0]["company"] or second["results"][0]["period"] != first["results"][0]["period"]
    with pytest.raises(ValueError):
        archive.search("营业收入", offset=-1)


def test_annual_search_promotes_summary_and_keeps_page_order(archive, tmp_path):
    archive.ingest({"sha256": "tables", "company": "表格公司", "period": "2025", "title": "年报",
                    "source_url": "https://example.org/tables", "fetched_at": utc_now(),
                    "path": str(tmp_path / "tables.pdf"), "pages": [
                        (1, "分季度主要财务指标\n第一季度 第二季度\n营业收入 300 310"),
                        (2, "主要会计数据\n" + "说明文字\n" * 160 + "营业收入（元） 1200 1100")]})
    query = "表格公司2025年度营业收入是多少"
    rows = archive.search(query)["results"]
    assert [r["page"] for r in rows] == [2, 1] and "1200" in rows[0]["excerpt"]
    assert rows == [archive.search(query, limit=1, offset=i)["results"][0] for i in range(2)]


def test_search_api_endpoint(archive, monkeypatch):
    from invest_rag.interfaces import api
    from invest_rag.memory.session import SessionStore

    monkeypatch.setattr(api, "load_service", lambda: SimpleNamespace(close=lambda: None, agent_runner=None))
    monkeypatch.setattr(api, "make_session_store", SessionStore)
    with TestClient(api.app) as client:
        api.app.state.archive = archive
        r = client.post("/api/search", json={"question": "甲公司2025年营业收入"})
        assert r.status_code == 200 and r.json()["total"] == 1 and r.json()["latency_ms"] >= 0
        assert client.post("/api/search", json={"question": " "}).status_code == 422

def test_existing_archive_migrates_index_counts(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript('''
            CREATE TABLE reports(id TEXT PRIMARY KEY,company TEXT,period TEXT,title TEXT,
                source_url TEXT,fetched_at TEXT,sha256 TEXT,path TEXT,pages INTEGER);
            CREATE VIRTUAL TABLE pages USING fts5(report_id UNINDEXED,page UNINDEXED,text UNINDEXED,terms);
            INSERT INTO reports VALUES('a','甲公司','2025','年报','https://example.org','2026','hash','a.pdf',3);
            INSERT INTO pages VALUES('a',1,'营业收入100元','营业 收入 100 元');
        ''')
    archive = ReportArchive(path)
    assert archive.catalog()["pages"] == 1
    assert archive.catalog()["documents"][0]["pages"] == 3
    assert archive.search("甲公司2025年营业收入")["total"] == 1
    # 重复启动不会重复导入或丢失原文。
    again = ReportArchive(path)
    assert again.search("甲公司2025年营业收入")["results"][0]["excerpt"] == "营业收入100元"
    archive.close()
    again.close()


def test_scoped_search_checks_exact_identity_after_fts_normalization(archive, tmp_path):
    # unicode61 会把这两个 ID 规范化成相同的 token，范围仍必须精确隔离。
    for company, digest in [("ACME", "Digest-ABC"), ("acme", "digest abc")]:
        archive.ingest({"sha256": digest, "company": company, "period": "2025",
                        "title": company, "source_url": "https://example.org", "fetched_at": utc_now(),
                        "path": str(tmp_path / "report.pdf"), "pages": [(1, "营业收入100元")]})
    result = archive.search("营业收入", company="ACME", period="2025")
    assert result["total"] == 1
    assert [row["company"] for row in result["results"]] == ["ACME"]
    # 指标只能匹配 terms 列，不能误命中新增的报告 ID 索引。
    assert archive.search("Digest", company="ACME")["total"] == 0


def test_parallel_readers_keep_scope_and_pagination(archive):
    from concurrent.futures import ThreadPoolExecutor

    def read(i):
        year = "2025" if i % 2 else "2024"
        found = archive.search("营业收入", company="甲公司", period=year)
        assert found["total"] == 1
        assert {(r["company"], r["period"]) for r in found["results"]} == {("甲公司", year)}
        return found

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert len(list(pool.map(read, range(64)))) == 64
    pages = [archive.search("营业收入", limit=1, offset=i)["results"][0] for i in range(3)]
    assert len({(r["company"], r["period"], r["page"]) for r in pages}) == 3


def test_migration_failure_rolls_back_original_index(tmp_path, monkeypatch):
    import sqlite3

    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript('''
            CREATE TABLE reports(id TEXT PRIMARY KEY,company TEXT,period TEXT,title TEXT,
                source_url TEXT,fetched_at TEXT,sha256 TEXT,path TEXT,pages INTEGER,indexed_pages INTEGER);
            CREATE VIRTUAL TABLE pages USING fts5(report_id UNINDEXED,page UNINDEXED,text UNINDEXED,terms);
            INSERT INTO reports VALUES('a','甲公司','2025','年报','https://example.org','2026','hash','a.pdf',1,1);
            INSERT INTO pages VALUES('a',1,'营业收入100元','营业 收入 100 元');
        ''')
    original_connect = sqlite3.connect

    def failing_connect(*args, **kwargs):
        db = original_connect(*args, **kwargs)
        db.set_authorizer(lambda action, _a, _b, _c, _d:
                          sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ALTER_TABLE else sqlite3.SQLITE_OK)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", failing_connect)
        with pytest.raises(sqlite3.DatabaseError):
            ReportArchive(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT text FROM pages WHERE terms MATCH '营业'").fetchone()[0] == "营业收入100元"
        assert db.execute("SELECT name FROM sqlite_master WHERE name='pages_scoped'").fetchone() is None
    migrated = ReportArchive(path)
    assert migrated.search("甲公司2025年营业收入")["total"] == 1
    migrated.close()


def test_pooled_readers_see_external_import_and_updates(archive, tmp_path):
    assert archive.search("甲公司2025年营业收入")["total"] == 1
    external = ReportArchive(archive.path)
    document = {"sha256": "new", "company": "丙公司", "period": "2025", "title": "新年报",
                "source_url": "https://example.org", "fetched_at": utc_now(),
                "path": str(tmp_path / "new.pdf"), "pages": [(1, "营业收入200元")]}
    external.ingest(document)
    assert archive.search("丙公司2025年营业收入")["total"] == 1
    document["pages"] = [(1, "净利润200元")]
    external.ingest(document)
    assert archive.search("丙公司2025年营业收入")["total"] == 0
    assert archive.search("丙公司2025年净利润")["total"] == 1
    external.close()
    archive.close()
    archive.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        archive.search("营业收入")


def test_import_during_search_keeps_one_consistent_snapshot(archive, tmp_path, monkeypatch):
    external = ReportArchive(archive.path)
    original_search = archive._search

    def import_then_search(*args):
        external.ingest({"sha256": "new", "company": "丙公司", "period": "2025", "title": "新年报",
                         "source_url": "https://example.org", "fetched_at": utc_now(),
                         "path": str(tmp_path / "new.pdf"), "pages": [(1, "营业收入200元")]})
        return original_search(*args)

    with monkeypatch.context() as patch:
        patch.setattr(archive, "_search", import_then_search)
        assert archive.search("营业收入")["total"] == 3
    assert archive.search("营业收入")["total"] == 4
    external.close()


def test_scope_filters_do_not_boost_short_reports_in_relevance(archive, tmp_path):
    for company, pages in [("长公司", 20), ("短公司", 2)]:
        archive.ingest({"sha256": "rank", "company": company, "period": "2030", "title": "排序测试",
                        "source_url": "https://example.org", "fetched_at": utc_now(),
                        "path": str(tmp_path / "report.pdf"),
                        "pages": [(1, "营业收入120亿元")] + [(i, "其他内容") for i in range(2, pages + 1)]})
    global_order = [r["company"] for r in archive.search("营业收入")["results"] if r["period"] == "2030"]
    scoped_order = [r["company"] for r in archive.search("营业收入", period="2030")["results"]]
    assert global_order == scoped_order == ["长公司", "短公司"]
