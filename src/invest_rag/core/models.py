from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    company: str
    period: str
    doc_type: str
    source_url: str
    source_file: str
    page: int | None = None
    section: str = ""
    start: int = 0
    end: int = 0
    parent_text: str = ""
    source_type: str = "report"
    fetched_at: str | None = None

    def to_dict(self):
        result = asdict(self)
        # 旧本地语料的序列化与指纹保持兼容。
        if self.source_type == "report" and self.fetched_at is None:
            result.pop("source_type")
            result.pop("fetched_at")
        return result


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: float
    bm25_score: float
    coverage: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self):
        return asdict(self)


@dataclass
class Answer:
    question: str
    answer: str
    status: str
    mode: str
    reason: str
    sources: list[dict] = field(default_factory=list)
    trace: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
