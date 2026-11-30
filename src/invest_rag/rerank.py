"""Cross-Encoder 精排：RRF 融合后取 top-N 候选 → 本地 bge-reranker 重排 → top-k。

位置：融合之后、门控之前。模型懒加载；未配置或未下载时返回 NullReranker，流程显式跳过并记录原因，
不会悄悄换成别的模型。推理失败时保留原 RRF 顺序并在 trace 中记录错误。
"""

import os
import time

DEFAULT_RERANKER = "BAAI/bge-reranker-base"


class NullReranker:
    """占位实现：不改动顺序。用于模型未就绪或显式关闭。"""

    enabled = False
    name = "none"

    def __init__(self, reason="not_configured"):
        self.reason = reason

    def rerank(self, query, passages, top_n):
        order = list(range(min(top_n, len(passages))))
        return order, [0.0] * len(passages), {"enabled": False, "reason": self.reason}


class CrossEncoderReranker:
    """基于 sentence-transformers CrossEncoder 的本地精排。首次调用时加载权重。"""

    enabled = True

    def __init__(self, model: str, max_passage_chars=1000):
        self.name = model
        self.max_passage_chars = max_passage_chars
        self._model = None
        self.calls = 0

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name, device="cpu", trust_remote_code=False, max_length=512)
        return self._model

    def rerank(self, query, passages, top_n):
        start = time.perf_counter()
        passages = [p[: self.max_passage_chars] for p in passages]
        scores = [float(s) for s in self._load().predict([[query, p] for p in passages], batch_size=8)]
        self.calls += 1
        order = sorted(range(len(passages)), key=lambda i: -scores[i])[:top_n]
        info = {
            "enabled": True,
            "model": self.name,
            "candidates": len(passages),
            "returned": len(order),
            "changed": order != sorted(order),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }
        return order, scores, info


def resolve_reranker(settings):
    """按配置决定精排器：本地目录直接可用；HF 标识符要求已在本地缓存，否则显式标记未就绪。"""
    model = settings.rerank_model
    if not model:
        return NullReranker("not_configured")
    if os.path.isdir(model):
        return CrossEncoderReranker(model)
    try:
        from huggingface_hub import snapshot_download

        return CrossEncoderReranker(snapshot_download(model, local_files_only=True))
    except Exception:
        return NullReranker(f"model_not_downloaded:{model}")
