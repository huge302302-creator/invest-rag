from invest_rag.core.workflow import RAGWorkflow, WorkflowState
from invest_rag.memory.session import ANSWER_HEAD_CHARS, Turn
from invest_rag.observability.metrics import Metrics
from invest_rag.observability.trace import Trace
from invest_rag.retrieval.router import DEFINITIONS, Router
from invest_rag.retrieval.service import Retriever


class RAGService:
    def __init__(self, store, encoder, settings, reranker=None):
        self.store, self.settings = store, settings
        self.retriever = Retriever(store, encoder, settings, reranker)
        self.router = Router(self.retriever.companies)
        self.metrics = Metrics()
        self.web_retriever = None
        if settings.web_enabled:
            from invest_rag.data.cninfo import CNInfoSource
            from invest_rag.retrieval.web import WebSearchRetriever

            self.web_retriever = WebSearchRetriever(CNInfoSource(settings.web_cache_dir), encoder, settings)
        self.workflow = RAGWorkflow(self)
        self.agent_runner = None
        if settings.agent_enabled:
            from invest_rag.core.agent_pool import AgentPool

            self.agent_runner = AgentPool(self)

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
            question, memory = session.resolve(raw, self.retriever.companies, filters)
            conversation = session.context_block()
        result = self._answer(question, filters, strategy, fusion, diversify, use_gate, enable_llm, memory, conversation)
        result.question = raw
        if session is not None:
            assert memory is not None  # session 非 None 时上面必已解析
            route = result.trace["route"]
            # 记录实际生效的主体（含 infer_filters 识别出的未入库公司），追问时才能继续拒答而不是换成别家。
            effective = result.trace.get("filters", {})
            companies = effective.get("company", route["companies"])
            periods = effective.get("period", route["periods"])
            companies = [companies] if isinstance(companies, str) else list(companies)
            periods = [periods] if isinstance(periods, str) else list(periods)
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
        if self.agent_runner is not None:
            return self.agent_runner.ask(question, filters, strategy, fusion, diversify, enable_llm, memory, conversation)
        trace = Trace()
        trace.set(retrieval_strategy=strategy, fusion=fusion, diversify=diversify, gate=use_gate)
        if memory:
            trace.set(memory=memory)
        state: WorkflowState = {"question": question, "filters": filters, "strategy": strategy, "fusion": fusion,
                                "diversify": diversify, "use_gate": use_gate, "enable_llm": enable_llm,
                                "conversation": conversation, "trace": trace, "result": None}
        result = self.workflow.graph.invoke(state)["result"]
        if enable_llm:
            from invest_rag.core.budget import RequestBudget
            from invest_rag.generation.narrative import organize_answer

            result = organize_answer(result, RequestBudget(self.settings.agent_profile()))
            if "presentation" in result.trace:
                trace.step("answer_composition", status=result.trace["presentation"]["status"])
                result.trace = {**result.trace, **trace.to_dict()}
        return result

    def _retrieve(self, question, route, filters, strategy, fusion, diversify):
        """COMPARE 且目标多于一个时按 公司×报告期 逐对检索，保证每个被请求的组合都有自己的候选。"""
        effective = self.retriever.infer_filters(question, filters, require_all=True)
        if any(not values for values in effective.values()):
            return [], effective
        pairs = [(c, p) for c in (effective.get("company") or [None])
                 for p in (effective.get("period") or [None])]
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
        effective.setdefault("company", [])
        effective.setdefault("period", [])
        return merged, effective

    def close(self):
        self.retriever.close()
        if self.agent_runner is not None:
            self.agent_runner.close()
        if self.web_retriever is not None:
            for retriever in self.web_retriever.indexes.values():
                retriever.close()
            self.web_retriever.source.client.close()

    def health(self):
        """实际后端能力：有无精排模型、有无 LLM key、索引指纹。"""
        import os

        reranker = self.retriever.reranker
        profile = self.settings.agent_profile()
        return {
            "retrieval_cache": {"enabled": self.retriever.cache is not None, **self.retriever.last_cache},
            "embedding_model": self.settings.model,
            "reranker": {"name": reranker.name, "enabled": reranker.enabled, **(
                {} if reranker.enabled else {"reason": getattr(reranker, "reason", None)}
            )},
            "llm_configured": bool(os.getenv("RAG_LLM_API_KEY") and os.getenv("RAG_LLM_MODEL")),
            "llm_enabled": os.getenv("RAG_ENABLE_LLM", "false").lower() == "true",
            "combined_generation": bool(self.agent_runner is not None and self.settings.agent_mode == "strict"
                                        and os.getenv("RAG_COMBINED_GENERATION", "true").lower() == "true"),
            "glossary_terms": len(DEFINITIONS),
            "index": self.store.manifest,
            "web": {"enabled": self.web_retriever is not None,
                    "provider": "cninfo_annual_report_title_search",
                    "threshold_margin": self.settings.web_threshold_margin},
            **({"agent": {"enabled": True, "mode": self.settings.agent_mode,
                          "workers": self.settings.agent_workers, "queue_capacity": self.settings.agent_queue_capacity,
                          "max_web_tries": 1 if self.settings.agent_mode == "strict" else None,
                          "max_tools": self.settings.multi_max_tools if self.settings.agent_mode == "multi" else None,
                          "max_retrievals": profile.agent_max_retrievals,
                          "max_tokens": profile.agent_max_tokens,
                          "max_seconds": profile.agent_max_seconds,
                          "deadline_enforced_by": "terminable_process"}} if self.agent_runner is not None else {}),
        }
