"""固定规则的联网检索工具，全文先隔离再分块，S3不进行重试或LLM改写。"""

import threading
from itertools import product

from invest_rag.core.models import Chunk
from invest_rag.data.documents import split_text
from invest_rag.data.manifest import digest
from invest_rag.guardrails.injection import scan_document
from invest_rag.indexing.store import IndexStore, embedding_text
from invest_rag.retrieval.service import Retriever


class WebSearchRetriever:
    def __init__(self, source, encoder, settings):
        self.source, self.encoder, self.settings = source, encoder, settings
        self._tls = threading.local()
        self.indexes = {}

    @property
    def last_trace(self):
        return getattr(self._tls, "trace", {})

    @last_trace.setter
    def last_trace(self, value):
        self._tls.trace = value

    def retrieve(self, question, filters, search_query=None, *, strategy="hybrid", fusion="rrf", diversify=True):
        self.last_trace = {"provider": "cninfo_annual_report_title_search", "requests": [], "quarantined": [],
                           "errors": [], "retrieved": [], "llm_used": search_query is not None}
        def values(key):
            return filters.get(key, []) if isinstance(filters.get(key, []), list) else [filters[key]]
        if filters.get("doc_type") and "年报" not in values("doc_type"):
            return []
        pairs = list(product(values("company"), values("period")))
        if not pairs or len(pairs) > 4:
            self.last_trace["skip_reason"] = "requires_one_to_four_explicit_company_year_pairs"
            return []
        hits = []
        for company, period in pairs:
            try:
                event_start = len(self.source.events)
                documents = (self.source.reports(company, period, search_query=search_query)
                             if search_query is not None else self.source.reports(company, period))
                self.last_trace["requests"].extend(self.source.events[event_start:])
                for document in documents:
                    # 防止其他提供方实现绕过全文扫描；命中时整份丢弃。
                    findings = scan_document(document["title"] + "\n" + "\n".join(t for _, t in document["pages"]))
                    if findings:
                        self.last_trace["quarantined"].append({"url": document["source_url"], "findings": findings})
                        continue
                    key = (document["sha256"], company, period, document["fetched_at"])
                    if key not in self.indexes:
                        chunks = []
                        for page, text in document["pages"]:
                            for start, end, section in split_text(text, self.settings.chunk_size, self.settings.overlap):
                                chunks.append(Chunk(
                                    id=digest(f"{key}:{page}:{start}:{end}")[:24],
                                    doc_id="web_" + digest(f"{document['source_url']}:{key}")[:20],
                                    title=document["title"], text=text[start:end], company=company, period=period,
                                    doc_type="年报", source_url=document["source_url"], source_file=str(document["path"]),
                                    page=page, section=section, start=start, end=end, parent_text=text,
                                    source_type="web", fetched_at=document["fetched_at"],
                                ))
                        if not chunks:
                            continue
                        vectors = self.encoder.encode([embedding_text(c) for c in chunks])
                        self.indexes[key] = Retriever(IndexStore(chunks, vectors,
                            {"index": IndexStore.index_config(self.settings)}), self.encoder, self.settings)
                    candidates, _ = self.indexes[key].search(question, {"company": company, "period": period},
                                                            strategy, fusion, diversify)
                    hits.extend(candidates)
                    self.last_trace["retrieved"].append({k: document[k] for k in [
                        "source_url", "fetched_at", "sha256", "title"]})
            except (OSError, ValueError, RuntimeError) as exc:
                self.last_trace["errors"].append({"company": company, "period": period, "error": type(exc).__name__, "reason": str(exc)[:200]})
            except Exception as exc:
                # 网络错误同样只能退回本地证据，不能导致无出处回答。
                self.last_trace["errors"].append({"company": company, "period": period, "error": type(exc).__name__})
        return hits
