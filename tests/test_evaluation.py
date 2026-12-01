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
