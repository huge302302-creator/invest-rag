from time import perf_counter

from .config import DISCLAIMER
from .generation import excerpt, gate, generate, policy_reason
from .models import Answer
from .retrieval import Retriever


class RAGService:
    def __init__(self, store, encoder, settings):
        self.store, self.settings = store, settings
        self.retriever = Retriever(store, encoder, settings)

    def ask(
        self,
        question,
        filters=None,
        strategy="hybrid",
        fusion="rrf",
        diversify=True,
        use_gate=True,
        enable_llm=False,
    ):
        question = question.strip()
        if not 1 <= len(question) <= 1000:
            raise ValueError("问题长度需在 1 到 1000 字之间")
        start = perf_counter()
        trace = {"strategy": strategy, "fusion": fusion, "diversify": diversify, "gate": use_gate}

        def refused(reason, status="insufficient_evidence"):
            trace["latency_ms"] = round((perf_counter() - start) * 1000, 1)
            return Answer(question, f"{reason}\n\n{DISCLAIMER}", status, "refusal", reason, trace=trace)

        reason = policy_reason(question)
        if reason:
            return refused(reason, "policy_refusal")
        hits, effective = self.retriever.search(question, filters, strategy, fusion, diversify)
        trace["filters"] = effective
        trace["retrieved"] = [
            {
                "id": h.chunk.id,
                "dense": round(h.dense_score, 4),
                "bm25": round(h.bm25_score, 4),
                "coverage": round(h.coverage, 4),
            }
            for h in hits
        ]
        supported = gate(hits, self.settings) if use_gate else hits
        seen_parents = set()
        supported = [
            h for h in supported if not (h.chunk.doc_id in seen_parents or seen_parents.add(h.chunk.doc_id))
        ]
        trace["passed_gate"] = len(supported)
        if not supported:
            return refused("当前语料与过滤条件下没有足够证据回答。请核对公司、报告期，或导入相关公开文档。")
        # 跨公司/跨报告期问题必须至少覆盖所请求的各个元数据值。
        for key in ["company", "period"]:
            values = effective.get(key, [])
            if isinstance(values, str):
                values = [values]
            if any(value not in {getattr(h.chunk, key) for h in supported} for value in values):
                return refused(
                    "检索证据未覆盖问题要求的全部公司或报告期，暂不能完成对比。请缩小问题范围或补充语料。"
                )
        requested_companies = effective.get("company", [])
        requested_periods = effective.get("period", [])
        if isinstance(requested_companies, str):
            requested_companies = [requested_companies]
        if isinstance(requested_periods, str):
            requested_periods = [requested_periods]
        available_pairs = {(h.chunk.company, h.chunk.period) for h in supported}
        if any(
            (company, period) not in available_pairs
            for company in requested_companies
            for period in requested_periods
        ):
            return refused(
                "证据缺少部分公司与报告期的组合，不能用其他公司的报告代替。请缩小对比范围或补充语料。"
            )
        answer, mode, notice = generate(question, supported, self.retriever.companies, enable_llm)
        sources = []
        for i, hit in enumerate(supported, 1):
            source = hit.to_dict()
            source["citation"] = i
            source["excerpt"] = excerpt(question, hit, self.retriever.companies)
            sources.append(source)
        trace["latency_ms"] = round((perf_counter() - start) * 1000, 1)
        return Answer(question, answer, "answered", mode, notice or "检索证据通过相关性门控", sources, trace)
