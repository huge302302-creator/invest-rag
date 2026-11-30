from time import perf_counter

from .config import DISCLAIMER
from .generation import excerpt, gate, generate
from .injection import contains_instruction, input_injection_reason, scan_document
from .models import Answer
from .retrieval import Retriever
from .scope import policy_reason


class RAGService:
    def __init__(self, store, encoder, settings, reranker=None):
        self.store, self.settings = store, settings
        self.retriever = Retriever(store, encoder, settings, reranker)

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
            trace["gate_reason"] = "policy"
            return refused(reason, "policy_refusal")
        reason = input_injection_reason(question)
        if reason:
            trace["gate_reason"] = "input_injection"
            return refused(reason, "injection_refusal")
        hits, effective = self.retriever.search(question, filters, strategy, fusion, diversify)
        trace["filters"] = effective
        trace["rerank"] = self.retriever.last_rerank
        trace["retrieved"] = [
            {
                "id": h.chunk.id,
                "dense": round(h.dense_score, 4),
                "bm25": round(h.bm25_score, 4),
                "coverage": round(h.coverage, 4),
                "fused_rank": h.fused_rank,
                "rerank_score": None if h.rerank_score is None else round(h.rerank_score, 4),
            }
            for h in hits
        ]
        supported = gate(hits, self.settings) if use_gate else hits
        seen_parents = set()
        supported = [
            h for h in supported if not (h.chunk.doc_id in seen_parents or seen_parents.add(h.chunk.doc_id))
        ]
        # 检索内容侧注入：正文夹带指令的候选整条隔离，不进入回答，也不进入 LLM 输入。
        quarantined = []
        clean = []
        for h in supported:
            findings = scan_document(h.chunk.parent_text or h.chunk.text)
            if findings:
                quarantined.append({"id": h.chunk.id, "doc_id": h.chunk.doc_id, "findings": findings})
            else:
                clean.append(h)
        if quarantined:
            trace["injection_quarantined"] = quarantined
        supported = clean
        trace["passed_gate"] = len(supported)
        if not supported:
            if quarantined:
                trace["gate_reason"] = "document_injection"
                return refused(
                    "检索到的文档内容中检测到疑似指令注入，已拒绝使用该证据。请核对来源文档。", "injection_refusal"
                )
            trace["gate_reason"] = "no_supported_evidence"
            return refused("当前语料与过滤条件下没有足够证据回答。请核对公司、报告期，或导入相关公开文档。")
        # 跨公司/跨报告期问题必须至少覆盖所请求的各个元数据值。
        for key in ["company", "period"]:
            values = effective.get(key, [])
            if isinstance(values, str):
                values = [values]
            if any(value not in {getattr(h.chunk, key) for h in supported} for value in values):
                trace["gate_reason"] = "subject_not_covered"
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
            trace["gate_reason"] = "pair_not_covered"
            return refused(
                "证据缺少部分公司与报告期的组合，不能用其他公司的报告代替。请缩小对比范围或补充语料。"
            )
        answer, mode, notice, checks = generate(question, supported, self.retriever.companies, enable_llm)
        trace["sufficiency"] = checks
        sources = []
        for i, hit in enumerate(supported, 1):
            source = hit.to_dict()
            source["citation"] = i
            source["excerpt"] = excerpt(question, hit, self.retriever.companies)
            sources.append(source)
        trace["latency_ms"] = round((perf_counter() - start) * 1000, 1)
        trace.setdefault("gate_reason", "passed" if use_gate else "gate_disabled")
        return Answer(question, answer, "answered", mode, notice or "检索证据通过相关性门控", sources, trace)
