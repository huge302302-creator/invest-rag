"""根据冻结E7和同协议HTTP基准给出S1精排决策，不自动覆盖用户配置。"""

import json
import sys
from datetime import datetime, timezone

from invest_rag.core.config import ROOT


def decide(e7, baseline, treatment):
    if e7.get("status") != "completed":
        raise ValueError("E7必须完整成功")
    for report in (baseline, treatment):
        if report["requests"] != 100 or report["failures"]:
            raise ValueError("每组需要100次完成且无传输失败的完整HTTP问答")
        if report.get("rerank_failures", 0):
            raise ValueError("精排发生推理失败，不能用于配置决策")
    if baseline["backend"]["reranker"]["enabled"] or not treatment["backend"]["reranker"]["enabled"]:
        raise ValueError("对照两组需要分别关闭和开启精排")
    if treatment.get("rerank_applied", 0) == 0:
        raise ValueError("精排组未实际调用精排")
    if baseline["business_refusals"]:
        raise ValueError("默认基线出现误拒答，需要先诊断")
    for key in ("requests", "warmup_requests", "distinct_cases", "cases_sha256", "selection", "strategy", "mode"):
        if baseline[key] != treatment[key]:
            raise ValueError(f"两组协议不一致：{key}")
    fingerprints = {e7["corpus_fingerprint"], baseline["backend"]["index"]["corpus_fingerprint"],
                    treatment["backend"]["index"]["corpus_fingerprint"]}
    if len(fingerprints) != 1:
        raise ValueError("评测语料指纹不一致")
    if baseline["backend"]["index"]["model_signature"] != treatment["backend"]["index"]["model_signature"]:
        raise ValueError("两组编码模型签名不一致")
    base, treat = e7["comparison"]["rrf_only"], e7["comparison"]["rrf_plus_cross_encoder"]
    gain = treat["all_sources_at_3"] - base["all_sources_at_3"]
    ratio = treatment["p95_ms"] / baseline["p95_ms"]
    regression = any(treat[key] < base[key] for key in ("hit_at_3", "all_sources_at_3")) or treatment["business_refusals"] > 0
    disable = regression or (gain < 0.02 and ratio >= 2)
    return {"status": "decided", "quality_regression_in_treatment": regression,
            "default_reranker": "off" if disable else "on", "gain_percentage_points": round(gain * 100, 4),
            "p95_ratio": round(ratio, 4),
            "criterion": "全部来源覆盖@3增益<2个百分点且HTTP P95至少翻倍时关闭；质量退化时保持关闭",
            "reason": "精排实验组来源覆盖下降，保持默认关闭，以无精排基线继续验收。" if regression else (
                "收益未达到阈值且延迟翻倍，保持默认精排配置为空。" if disable else
                "按任务书保留精排，需要显式设置RAG_RERANKER_MODEL并在health核实。")}


def main():
    def read(name):
        return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))

    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              **decide(read("e7_rerank.json"), read("p95.json"), read("p95-rerank.json"))}
    (ROOT / "reports/rerank-decision.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
