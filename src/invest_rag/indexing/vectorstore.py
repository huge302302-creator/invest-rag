"""LangChain HNSW 适配；原生 IDSelector 限定召回范围，复用持久化图。"""

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore


class BGEEmbeddings(Embeddings):
    def __init__(self, encoder):
        self.encoder = encoder

    def embed_documents(self, texts):
        return self.encoder.encode(texts).tolist()

    def embed_query(self, text):
        return self.encoder.encode([text], query=True)[0].tolist()


class ReadOnlyDocstore:
    def __init__(self, documents):
        self.documents = documents

    def search(self, key):
        return self.documents.get(key, "Document not found")


class ScopedFAISS(VectorStore):
    def __init__(self, store, encoder):
        self.store = store
        documents = {
            chunk.id: Document(page_content=chunk.text, metadata={**chunk.to_dict(), "row_index": i})
            for i, chunk in enumerate(store.chunks)
        }
        self._scope_rows: dict[str, dict[str, set[int]]] = {}
        for key in ("company", "period", "doc_type"):
            groups: dict[str, set[int]] = {}
            for i, chunk in enumerate(store.chunks):
                groups.setdefault(getattr(chunk, key), set()).add(i)
            self._scope_rows[key] = groups
        self.embedding_function = BGEEmbeddings(encoder)
        self.index = store.faiss
        self.docstore = ReadOnlyDocstore(documents)
        self.index_to_docstore_id = {i: c.id for i, c in enumerate(store.chunks)}

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, **kwargs):
        raise NotImplementedError("请通过 IndexStore.build 构建带来源与版本校验的索引")

    def _embed_query(self, query):
        return self.embedding_function.embed_query(query)

    def similarity_search(self, query, k=4, **kwargs):
        return [document for document, _ in self.similarity_search_with_score(query, k=k, **kwargs)]

    def eligible_indices(self, requested):
        eligible = None
        for key, value in requested.items():
            values = value if isinstance(value, list) else [value]
            if key == "row_index":
                matched = {i for i in values if isinstance(i, int) and 0 <= i < len(self.store.chunks)}
            elif key in self._scope_rows:
                matched = set().union(*(self._scope_rows[key].get(v, set()) for v in values))
            else:
                matched = set()
                for i in range(len(self.store.chunks)) if eligible is None else eligible:
                    document = self.docstore.search(self.index_to_docstore_id[i])
                    if isinstance(document, Document) and document.metadata.get(key) in values:
                        matched.add(i)
            eligible = matched if eligible is None else eligible & matched
        return sorted(eligible) if eligible is not None else list(range(len(self.store.chunks)))

    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None, fetch_k=20, **kwargs):
        if k < 1 or not self.store.chunks:
            return []
        eligible = self.eligible_indices(filter) if filter else None
        if eligible == []:
            return []
        count = min(k, len(eligible) if eligible is not None else len(self.store.chunks))
        params = faiss.SearchParametersHNSW()
        params.efSearch = max(self.store.manifest["index"]["ef_search"], count)
        if eligible is not None:
            ids = np.asarray(eligible, dtype="int64")
            params.sel = faiss.IDSelectorBatch(ids)
        vector = np.ascontiguousarray([embedding], dtype="float32")
        scores, indices = self.index.search(vector, count, params=params)
        allowed = set(eligible) if eligible is not None else None
        return [(self.docstore.search(self.index_to_docstore_id[int(i)]), float(score))
                for i, score in zip(indices[0], scores[0]) if i >= 0 and (allowed is None or int(i) in allowed)]

    def similarity_search_with_score(self, query, k=4, filter=None, fetch_k=20, **kwargs):
        requested = filter or {}
        scope = [value for key in ("company", "period")
                 for value in (requested.get(key, []) if isinstance(requested.get(key, []), list)
                               else [requested[key]]) if value and value not in query]
        vector = self._embed_query(" ".join(scope + [query]))
        return self.similarity_search_with_score_by_vector(vector, k=k, filter=filter, **kwargs)
