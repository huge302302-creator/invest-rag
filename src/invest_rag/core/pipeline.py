from invest_rag.core.config import DISCLAIMER
from invest_rag.core.models import Answer
from invest_rag.generation.compose import generate
from invest_rag.generation.context import excerpt
from invest_rag.generation.gate import gate
from invest_rag.guardrails.injection import input_injection_reason, scan_document
from invest_rag.guardrails.scope import policy_reason
from invest_rag.memory.session import ANSWER_HEAD_CHARS, Turn
from invest_rag.observability.metrics import Metrics
from invest_rag.observability.trace import Trace
from invest_rag.retrieval.router import DEFINITIONS, Router, glossary_answer
from invest_rag.retrieval.service import Retriever


class RAGService:
    def __init__(self, store, encoder, settings, reranker=None):
        self.store, self.settings = store, settings
        self.retriever = Retriever(store, encoder, settings, reranker)
        self.router = Router(self.retriever.companies)
        self.metrics = Metrics()

    def ask(
        self,
        question,
        filters=None,
        strategy="hybrid",
        fusion="rrf",
        diversify=True,
        use_gate=True,
        enable_llm=False,
        session=None,
    ):
        """带会话时先做指代消解，补全后的提问进入路由/检索/生成；会话上下文进入 LLM 输入。"""
        raw = question.strip()
        if not 1 <= len(raw) <= 1000:
            raise ValueError("问题长度需在 1 到 1000 字之间")
        memory, conversation = None, ""
        if session is not None:
            question, memory = session.resolve(raw, self.retriever.companies)
            conversation = session.context_block()
        result = self._answer(question, filters, strategy, fusion, diversify, use_gate, enable_llm, memory, conversation)
        result.question = raw
        if session is not None:
            assert memory is not None  # session 非 None 时上面必已解析
            route = result.trace["route"]
            # 记录实际生效的主体（含 infer_filters 识别出的未入库公司），追问时才能继续拒答而不是换成别家。
            effective = result.trace.get("filters", {})
            companies = list(effective.get("company") or route["companies"])
            periods = list(effective.get("period") or route["periods"])
            inherited = memory["inherited"]
            if inherited["company"] or inherited["period"]:
                subject = "·".join(inherited["company"] + inherited["period"])
                result.reason = f"{result.reason}（已按上文补全主体：{subject}）"
            session.record(
                Turn(
                    index=len(session.turns) + 1,
                    question=raw,
                    resolved_question=question,
                    companies=companies,
                    periods=periods,
                    status=result.status,
                    strategy=route["strategy"],
                    citations=[f"{s['chunk']['company']}·{s['chunk']['period']}" for s in result.sources],
                    answer_head=result.answer[:ANSWER_HEAD_CHARS],
                )
            )
            result.trace["memory"]["session"] = session.stats()
        self.metrics.record(result)
        return result

    def _answer(
        self, question, filters, strategy, fusion, diversify, use_gate, enable_llm, memory=None, conversation=""
    ):
        trace = Trace()
        trace.set(retrieval_strategy=strategy, fusion=fusion, diversify=diversify, gate=use_gate)
        if memory:
            trace.set(memory=memory)

        def refused(reason, status):
            trace.set(strategy="REFUSE")
            trace.step("refused", status=status)
            return Answer(question, f"{reason}\n\n{DISCLAIMER}", status, "refusal", reason, trace=trace.to_dict())

        route = self.router.route(question, filters)
        trace.set(route=route.to_dict(), strategy=route.strategy)
        trace.step("route", strategy=route.strategy, reason=route.reason)

        reason = policy_reason(question)
        if reason:
            trace.set(gate_reason="policy")
            return refused(reason, "policy_refusal")
        reason = input_injection_reason(question)
        if reason:
            trace.set(gate_reason="input_injection")
            return refused(reason, "injection_refusal")
        trace.step("input_guardrails")

        if route.strategy == "DIRECT":
            # 概念题不检索：省掉一次编码+召回，并明确标注答案不来自入库报告。
            trace.set(
                gate_reason="glossary",
                retrieval_skipped=True,
                retrieved=[],
                passed_gate=0,
                sufficiency={"sufficient": True, "source": "glossary"},
            )
            trace.step("glossary_answer", terms=route.glossary)
            return Answer(
                question, f"{glossary_answer(route.glossary)}\n\n{DISCLAIMER}", "answered", "glossary",
                "概念直答，未检索入库报告", [], trace.to_dict(),
            )

        hits, effective = self._retrieve(question, route, filters, strategy, fusion, diversify)
        trace.set(filters=effective, rerank=self.retriever.last_rerank)
        trace.set(
            retrieved=[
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
        )
        trace.step("retrieval", candidates=len(hits), rerank=self.retriever.last_rerank.get("enabled"))

        supported = gate(hits, self.settings) if use_gate else hits
        seen_parents, deduped = set(), []
        for h in supported:
            if h.chunk.doc_id not in seen_parents:
                seen_parents.add(h.chunk.doc_id)
                deduped.append(h)
        supported = deduped
        trace.step("gate", passed=len(supported), of=len(hits), enabled=use_gate)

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
            trace.set(injection_quarantined=quarantined)
        supported = clean
        trace.set(passed_gate=len(supported))
        trace.step("document_guardrails", quarantined=len(quarantined))
        if not supported:
            if quarantined:
                trace.set(gate_reason="document_injection")
                return refused(
                    "检索到的文档内容中检测到疑似指令注入，已拒绝使用该证据。请核对来源文档。", "injection_refusal"
                )
            trace.set(gate_reason="no_supported_evidence")
            return refused("当前语料与过滤条件下没有足够证据回答。请核对公司、报告期，或导入相关公开文档。", "insufficient_evidence")
        # 跨公司/跨报告期问题必须至少覆盖所请求的各个元数据值。
        for key in ["company", "period"]:
            values = effective.get(key, [])
            if isinstance(values, str):
                values = [values]
            if any(value not in {getattr(h.chunk, key) for h in supported} for value in values):
                trace.set(gate_reason="subject_not_covered")
                return refused(
                    "检索证据未覆盖问题要求的全部公司或报告期，暂不能完成对比。请缩小问题范围或补充语料。",
                    "insufficient_evidence",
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
            trace.set(gate_reason="pair_not_covered")
            return refused(
                "证据缺少部分公司与报告期的组合，不能用其他公司的报告代替。请缩小对比范围或补充语料。",
                "insufficient_evidence",
            )
        trace.step("coverage_check", companies=requested_companies, periods=requested_periods)

        answer, mode, notice, checks = generate(
            question, supported, self.retriever.companies, enable_llm, conversation=conversation
        )
        trace.set(sufficiency=checks, gate_reason="passed" if use_gate else "gate_disabled")
        trace.step("generation", mode=mode, sufficient=checks["sufficient"], conversation=bool(conversation))
        sources = []
        for i, hit in enumerate(supported, 1):
            source = hit.to_dict()
            source["citation"] = i
            source["excerpt"] = excerpt(question, hit, self.retriever.companies)
            sources.append(source)
        return Answer(question, answer, "answered", mode, notice or "检索证据通过相关性门控", sources, trace.to_dict())

    def _retrieve(self, question, route, filters, strategy, fusion, diversify):
        """COMPARE 且目标多于一个时按 公司×报告期 逐对检索，保证每个被请求的组合都有自己的候选。"""
        pairs = [(c, p) for c in (route.companies or [None]) for p in (route.periods or [None])]
        if route.strategy != "COMPARE" or len(pairs) < 2:
            return self.retriever.search(question, filters, strategy, fusion, diversify)
        per_pair = 1 if len(pairs) > self.settings.top_k else max(1, self.settings.top_k // len(pairs))
        merged, seen = [], set()
        for company, period in pairs:
            scoped = {k: v for k, v in (filters or {}).items() if k not in {"company", "period"}}
            if company:
                scoped["company"] = company
            if period:
                scoped["period"] = period
            for hit in self.retriever.search(question, scoped, strategy, fusion, diversify, top_k=per_pair)[0]:
                if hit.chunk.id not in seen:
                    seen.add(hit.chunk.id)
                    merged.append(hit)
        effective = {"company": route.companies, "period": route.periods}
        effective.update({k: v for k, v in (filters or {}).items() if k == "doc_type"})
        return merged, effective

    def health(self):
        """实际后端能力：有无精排模型、有无 LLM key、索引指纹。"""
        import os

        reranker = self.retriever.reranker
        return {
            "embedding_model": self.settings.model,
            "reranker": {"name": reranker.name, "enabled": reranker.enabled, **(
                {} if reranker.enabled else {"reason": getattr(reranker, "reason", None)}
            )},
            "llm_configured": bool(os.getenv("RAG_LLM_API_KEY") and os.getenv("RAG_LLM_MODEL")),
            "llm_enabled": os.getenv("RAG_ENABLE_LLM", "false").lower() == "true",
            "glossary_terms": len(DEFINITIONS),
            "index": self.store.manifest,
        }
