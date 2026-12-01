import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = ROOT / "data/corpus"
    index_dir: Path = ROOT / "data/index"
    cache_dir: Path = ROOT / "data/embedding_cache"
    chunk_size: int = 500
    overlap: int = 100
    top_k: int = 3
    recall_k: int = 20
    rrf_k: int = 60
    dense_threshold: float = 0.48
    coverage_threshold: float = 0.45
    mmr_lambda: float = 0.8
    rerank_candidates: int = 20
    web_enabled: bool = False
    web_cache_dir: Path = ROOT / "data/online"
    web_threshold_margin: float = 0.05
    agent_enabled: bool = False
    agent_max_retrievals: int = 2
    agent_max_tokens: int = 16384
    agent_max_seconds: float = 120

    def __post_init__(self):
        if not 1 <= self.agent_max_retrievals <= 16 or not 1 <= self.agent_max_tokens <= 200000:
            raise ValueError("Agent检索次数须为1至16，token预算须为1至200000")
        if not 0 < self.agent_max_seconds <= 600:
            raise ValueError("Agent时间预算须大于0且不超过600秒")

    @property
    def model(self) -> str:
        configured = os.getenv("RAG_EMBEDDING_MODEL")
        if configured:
            return configured
        local = Path("C:/research/Git-Hub/all-in-rag/models/bge-small-zh-v1.5")
        return str(local) if (local / "model.safetensors").exists() else "BAAI/bge-small-zh-v1.5"

    @property
    def rerank_model(self) -> str:
        """精排模型：本地目录或 HF 标识符；留空表示不启用精排。"""
        return os.getenv("RAG_RERANKER_MODEL", "").strip()


DISCLAIMER = "本回答仅用于公开信息检索与学习，不构成投资建议。历史报告不代表当前情况。"
