"""S1 评测本身的回归，验证失败分母、盲测标签及精排观测来源。"""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revenue_audit_uses_response_citations_and_rejects_parent_only_note():
    audit = script("check_evidence_quality")
    citation = {"company": "五粮液", "period": "2022", "source_url": audit.WULIANGYE_REPORT,
                "page": 12, "excerpt": "单位：元\n营业收入合计 73,968,640,704.54"}
    row = {"response": {"status": "answered", "citations": [citation]}}
    assert audit.revenue_supported(row)
    citation.update(page=146, excerpt="营业收入和营业成本\n上期发生额6072.98元")
    assert not audit.revenue_supported(row)


def test_calculation_audit_replays_api_citations_against_tool_snapshots():
    audit = script("check_evidence_quality")
    parent = "营业收入100元；其他收入200元"
    number = {"source": 1, "start": 4, "end": 7, "literal": "100"}
    row = {"id": "example", "response": {"status": "answered",
           "citations": [{"citation": 1, "chunk_id": "a", "excerpt": "营业收入100元"}],
           "trace": {"tools": [{"evidence_snapshot": [{"chunk": {"id": "a", "parent_text": parent}}]}],
                     "calculations": [{"left": number, "right": number}]}}}
    assert all(c["passed"] for c in audit.check_calculation_spans([row]))
    row["response"]["citations"][0]["excerpt"] = "其他收入200元"
    assert not any(c["passed"] for c in audit.check_calculation_spans([row]))


def test_table_context_audit_replays_independent_header_and_rejects_wrong_document():
    from copy import deepcopy

    audit = script("check_table_context")
    scope = {"company": "甲公司", "period": "2023", "source_url": "https://example.org/a.pdf",
             "source_type": "web", "doc_id": "a"}
    quote = "单位：万元\n项目2023年度2022年度"
    chunk = {**scope, "id": "header", "page": 119, "parent_text": quote, "start": 0, "end": len(quote)}
    header = {**scope, "citation": 2, "chunk_id": "header", "page": 119, "excerpt": quote}
    value = {**scope, "citation": 1, "page": 120, "excerpt": "营业收入100.00 90.00"}
    link = {"value_citation": 1, "context_citation": 2, "reason": "adjacent_statement_header",
            "evidence": {"chunk": chunk, "excerpt": quote, "citation": 2}}
    row = {"response": {"status": "answered", "citations": [value, header],
                        "trace": {"steps": [{"step": "table_context", "links": [link]}]}}}
    case = {**scope, "value_page": 120, "literal": "100.00", "context_page": 119,
            "unit": "万元", "reason": "adjacent_statement_header"}
    assert audit.validate_link(row, link) and audit.case_supported(case, row)
    forged = deepcopy(row)
    forged["response"]["citations"][1]["doc_id"] = "other_pdf"
    assert not audit.case_supported(case, forged)
    forged = deepcopy(link)
    forged["evidence"]["chunk"]["start"] = 1
    assert not audit.validate_link(row, forged)
    row["response"]["citations"] = [value]
    assert not audit.validate_link(row, link)


def test_latency_counts_transport_failure_and_business_refusal():
    benchmark = script("benchmark_latency").benchmark
    requests = []

    def handle(request):
        if request.url.path == "/api/health":
            return httpx.Response(200, json={"backend": {"llm_enabled": False}})
        requests.append(json.loads(request.content))
        if len(requests) == 3:
            return httpx.Response(429)
        status = "insufficient_evidence" if len(requests) == 4 else "answered"
        return httpx.Response(200, json={"answer": "原文", "citations": [], "strategy": "FACTUAL",
                                       "gate_reason": "passed", "trace_id": "t", "status": status})

    with httpx.Client(transport=httpx.MockTransport(handle), base_url="http://local") as client:
        report = benchmark(client, [{"id": "Q1", "question": "营业收入"}], count=3, warmup=1)
    assert report["requests"] == 3 and report["failures"] == 1 and report["business_refusals"] == 1
    assert len(report["rows"]) == 3 and report["rows"][1]["http_status"] == 429
    assert all("session_id" not in r and r["strategy"] == "hybrid" for r in requests)


def test_latency_rejects_paid_model_and_invalid_warmup():
    benchmark = script("benchmark_latency").benchmark
    with httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"backend": {"llm_enabled": True}})
    ), base_url="http://local") as client:
        with pytest.raises(ValueError, match="本地摘录"):
            benchmark(client, [{"id": "Q1", "question": "问题"}])
        with pytest.raises(ValueError, match="非空"):
            benchmark(client, [])


def test_blind_set_requires_30_unique_boolean_labels(tmp_path):
    reader = script("evaluate_blind").read_dataset
    rows = [{"id": f"B{i}", "question": "独立问题", "answerable": bool(i % 2)} for i in range(30)]
    path = tmp_path / "blind.jsonl"

    def write():
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    write()
    loaded, digest = reader(path)
    assert len(loaded) == 30 and len(digest) == 64
    rows[-1]["id"] = "B0"
    write()
    with pytest.raises(ValueError, match="唯一"):
        reader(path)
    rows[-1]["id"] = "B29"
    rows[-1]["answerable"] = "false"
    write()
    with pytest.raises(ValueError, match="布尔"):
        reader(path)


def test_e7_uses_single_search_and_its_rerank_observation():
    evaluate = script("evaluate_rerank").evaluate_rerank
    from types import SimpleNamespace

    class Retriever:
        reranker = SimpleNamespace(name="test-reranker")
        last_candidates = ["correct", "other"]
        last_rerank = {"enabled": True, "changed": True, "latency_ms": 12}

        def search(self, query, filters, top_k):
            assert top_k == 3
            return [SimpleNamespace(chunk=SimpleNamespace(doc_id="correct"))], {}

    result = evaluate(Retriever(), [{"id": "Q1", "question": "问题", "filters": {},
                                     "expected_groups": [["correct"]]}])
    assert result["mrr_at_20"] == 1 and result["rerank_applied"] == 1
    assert result["rows"][0]["rerank_latency_ms"] == 12


def test_rerank_decision_requires_comparable_complete_runs():
    decide = script("decide_rerank").decide
    baseline = {"requests": 100, "warmup_requests": 30, "distinct_cases": 30, "cases_sha256": "same", "selection": "fixed",
                "strategy": "hybrid", "mode": "local_extractive", "failures": 0, "business_refusals": 0,
                "p95_ms": 20, "backend": {"reranker": {"enabled": False},
                                           "index": {"corpus_fingerprint": "same", "model_signature": "same"}}}
    from copy import deepcopy

    treatment = deepcopy(baseline)
    treatment.update(p95_ms=100, rerank_applied=100)
    treatment["backend"]["reranker"]["enabled"] = True
    e7 = {"status": "completed", "corpus_fingerprint": "same", "comparison": {
        "rrf_only": {"all_sources_at_3": 1, "hit_at_3": 1},
        "rrf_plus_cross_encoder": {"all_sources_at_3": 1, "hit_at_3": 1}}}
    result = decide(e7, baseline, treatment)
    assert result["default_reranker"] == "off" and result["p95_ratio"] == 5
    treatment["requests"] = 99
    with pytest.raises(ValueError, match="100"):
        decide(e7, baseline, treatment)


def test_cfqa_sampling_preserves_external_text_and_is_order_independent():
    prepare = script("prepare_cfqa")
    rows = json.loads((prepare.EXTERNAL / "split_by_year_test.json").read_text(encoding="utf-8"))
    selected = prepare.sample(rows)
    assert selected == prepare.sample(list(reversed(rows)))
    assert len(selected) == 30 and sum(r["answerable"] for r in selected) == 15
    upstream = {r["id"]: r for r in rows}
    for case in selected:
        original = upstream[case["upstream_id"]]
        assert case["question"] == original["问题"]
        assert case["reference_answer"] == original["答案"]
        assert case["answerable"] == (case["filters"]["company"] == "海天味业")
    assert len({r["stock_code"] for r in selected if not r["answerable"]}) == 15


def test_external_protocol_rejects_wrong_frozen_hash_and_paths():
    external = script("evaluate_blind").external_settings
    cases = [{"answerable": True}, {"answerable": False}]
    manifest = {"dataset_kind": "public_external_holdout", "dataset_sha256": "frozen", "positive": 1,
                "questions": 2, "corpus_dir": "data/benchmarks/cfqa/corpus", "index_dir": "data/benchmarks/cfqa/index"}
    assert external(manifest, cases, "frozen").corpus_dir.name == "corpus"
    with pytest.raises(ValueError, match="摘要"):
        external(manifest, cases, "changed")
    manifest["corpus_dir"] = "../../outside"
    with pytest.raises(ValueError, match="项目内"):
        external(manifest, cases, "frozen")


def test_external_gold_page_metric_uses_returned_citations():
    from types import SimpleNamespace

    from invest_rag.core.models import Answer

    evaluate = script("evaluate_blind").evaluate
    cases = [{"id": "positive", "question": "有证据", "answerable": True, "gold_page_groups": [[16], [24]]},
             {"id": "negative", "question": "无报告", "answerable": False}]

    def ask(question, filters, enable_llm):
        if question == "有证据":
            return Answer(question, "原文", "answered", "extractive", "通过", [{"chunk": {"page": 24}}])
        return Answer(question, "缺证", "insufficient_evidence", "refusal", "缺报告")

    result = evaluate(SimpleNamespace(ask=ask), cases)
    assert result["positive_gold_page_hit_rate"] == 1
    assert result["status_accuracy"] == 1 and result["answer_correctness"] is None
