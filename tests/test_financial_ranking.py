from dataclasses import replace

import pytest
from test_pipeline import LocalEncoder, write_doc

from invest_rag.core.config import Settings
from invest_rag.indexing.store import IndexStore
from invest_rag.retrieval.financial import intent
from invest_rag.retrieval.service import Retriever


@pytest.fixture
def financial_retriever(tmp_path):
    for name, body, page in [("parent", "母公司 利润表\n营业收入 900亿元。\n", 1),
                             ("consolidated", "合并 利润表\n营业收入 1200亿元。\n", 2),
                             ("summary", "主要会计数据\n营业收入 1200亿元。\n", 99)]:
        path = write_doc(tmp_path, name, "甲公司", "2025", body)
        path.write_text(path.read_text(encoding="utf-8").replace('"page": 5', f'"page": {page}'), encoding="utf-8")
    encoder = LocalEncoder()
    settings = replace(Settings(), corpus_dir=tmp_path)
    return Retriever(IndexStore.build(settings, encoder, persist=False), encoder, settings)


def test_group_metric_prefers_annual_summary_without_assuming_early_page(financial_retriever):
    hits, _ = financial_retriever.search("甲公司2025年营业收入是多少")
    assert hits and all(h.chunk.doc_id == "summary" for h in hits)


def test_explicit_parent_scope_does_not_get_group_revenue(financial_retriever):
    hits, _ = financial_retriever.search("甲公司2025年母公司营业收入是多少")
    assert hits and all(h.chunk.doc_id == "parent" for h in hits)


def test_consolidated_table_remains_available_without_summary(tmp_path):
    write_doc(tmp_path, "a", "甲公司", "2025", "母公司 利润表\n营业收入 900亿元。\n")
    write_doc(tmp_path, "b", "甲公司", "2025", "合并 利润表\n营业收入 1200亿元。\n")
    encoder = LocalEncoder()
    settings = replace(Settings(), corpus_dir=tmp_path)
    retriever = Retriever(IndexStore.build(settings, encoder, persist=False), encoder, settings)
    hits, _ = retriever.search("甲公司2025年营业收入是多少")
    assert hits and all(h.chunk.doc_id == "b" for h in hits)


@pytest.mark.parametrize("question", ["产品甲的营业收入", "营业收入占比", "母公司与合并营业收入对比",
                                     "资本化研发投入金额", "扣非归母净利润", "第一季度营业收入", "总资产收益率"])
def test_qualified_questions_do_not_get_forced_annual_total(question):
    assert intent(question) is None


def test_parent_shareholder_profit_is_a_group_metric():
    assert intent("归属于母公司股东的净利润") == ("profit", "group")
    assert intent("2025年度的营业收入") == ("revenue", "group")


def test_pdf_line_wrapping_is_allowed_only_within_one_real_quote():
    from invest_rag.guardrails.faithfulness import sufficiency

    assert sufficiency("营业收入是多少", ["营业\n收入 100元"])["sufficient"]
    assert not sufficiency("营业收入是多少", ["营业", "收入 100元"])["sufficient"]


def test_annual_excerpt_does_not_switch_to_quarterly_row_on_same_page():
    from types import SimpleNamespace

    from invest_rag.generation.context import excerpt

    text = ("主要会计数据\n2025 年 2024 年\n营业收入（元） 1200 1100\n" + "附注说明\n" * 200 +
            "分季度主要财务指标\n第一季度 第二季度\n营业收入 300 310\n")
    hit = SimpleNamespace(chunk=SimpleNamespace(section="年度报告", parent_text=text, text=text[-150:]))
    quote = excerpt("甲公司2025年的营业收入是多少？", hit, ["甲公司"])
    assert "营业收入（元） 1200" in quote and "营业收入 300" not in quote
