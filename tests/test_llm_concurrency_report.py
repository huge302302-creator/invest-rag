import importlib.util
from pathlib import Path


def test_rejections_do_not_inflate_success_throughput_or_latency():
    path = Path(__file__).resolve().parents[1] / "scripts/benchmark_llm_concurrency.py"
    spec = importlib.util.spec_from_file_location("llm_concurrency", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.summarize([{"quality_ok": True, "wall_ms": 1000, "http_status": 200},
                               {"quality_ok": False, "wall_ms": 1, "http_status": 429}], 2, 16)
    assert report["success_qps"] == .5 and report["response_qps"] == 1
    assert report["success_p50_ms"] == 1000 and report["capacity_rejections"] == 1
    assert module.percentile([], .95) is None
