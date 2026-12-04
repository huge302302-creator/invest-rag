import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = ROOT / "data/corpus"
    index_dir: Path = ROOT / "data/index"
    cache_dir: Path = ROOT / "data/embedding_cache"
    archive_path: Path | None = None
    chunk_method: str = "paragraph_chars"
    chunk_size: int = 500
    overlap: int = 100
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    top_k: int = 3
    recall_k: int = 20
    rrf_k: int = 60
    dense_threshold: float = 0.48
    coverage_threshold: float = 0.45
    mmr_lambda: float = 0.8
    rerank_candidates: int = 20
    retrieval_cache_enabled: bool = False
    web_enabled: bool = False
    web_cache_dir: Path = ROOT / "data/online"
    web_threshold_margin: float = 0.05
    agent_enabled: bool = False
    agent_max_retrievals: int = 2
    agent_max_tokens: int = 16384
    agent_max_seconds: float = 120
    agent_mode: str = "strict"
    agent_workers: int = 2
    agent_queue_capacity: int = 8
    agent_queue_seconds: float = 5
    multi_max_tools: int = 8
    multi_warn_tools: int = 6
    multi_max_retrievals: int = 8
    multi_max_tokens: int = 131072
    multi_max_seconds: float = 240

    def __post_init__(self):
        if not 1 <= self.agent_workers <= 8 or not 0 <= self.agent_queue_capacity <= 64 or not 0 < self.agent_queue_seconds <= 60:
            raise ValueError("Agent进程数须为1至8，等待容量0至64，等待期限须在0至60秒之间")
        if (not 2 <= self.hnsw_m <= 128 or not self.hnsw_m <= self.hnsw_ef_construction <= 4096
                or not 1 <= self.hnsw_ef_search <= 4096):
            raise ValueError("HNSW 参数须满足 2<=M<=128、M<=efConstruction<=4096、1<=efSearch<=4096")
        if not 1 <= self.agent_max_retrievals <= 16 or not 1 <= self.agent_max_tokens <= 200000:
            raise ValueError("Agent检索次数须为1至16，token预算须为1至200000")
        if not 0 < self.agent_max_seconds <= 600:
            raise ValueError("Agent时间预算须大于0且不超过600秒")
        if self.agent_mode not in {"strict", "multi", "crag"} or not 1 <= self.multi_max_tools <= 12:
            raise ValueError("模式须为strict/multi/crag，多工具调用上限须为1至12")
        if not 1 <= self.multi_warn_tools <= self.multi_max_tools:
            raise ValueError("工具告警阈值不能超过工具调用上限")
        if not 1 <= self.multi_max_retrievals <= 16 or not 1 <= self.multi_max_tokens <= 200000 or not 0 < self.multi_max_seconds <= 600:
            raise ValueError("多工具预算超出支持范围")

    def agent_profile(self):
        if self.agent_mode == "strict":
            return self
        return replace(self, agent_max_retrievals=self.multi_max_retrievals,
                       agent_max_tokens=self.multi_max_tokens, agent_max_seconds=self.multi_max_seconds)

    @property
    def model(self) -> str:
        # 本机模型目录用 .env 的 RAG_EMBEDDING_MODEL 指定；不在源码写死机器绝对路径。
        return os.getenv("RAG_EMBEDDING_MODEL", "").strip() or "BAAI/bge-small-zh-v1.5"

    @property
    def rerank_model(self) -> str:
        """精排模型：本地目录或 HF 标识符；留空表示不启用精排。"""
        return os.getenv("RAG_RERANKER_MODEL", "").strip()


DISCLAIMER = "本回答仅用于公开信息检索与学习，不构成投资建议。历史报告不代表当前情况。"
