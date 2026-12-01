"""LangChain FAISS适配，检索前筛选元数据，持久化仍由IndexStore管理。"""

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class BGEEmbeddings(Embeddings):
    def __init__(self, encoder):
        self.encoder = encoder

    def embed_documents(self, texts):
        return self.encoder.encode(texts).tolist()

    def embed_query(self, text):
        return self.encoder.encode([text], query=True)[0].tolist()


class ScopedFAISS(FAISS):
    def __init__(self, store, encoder):
        self.store = store
        documents = {
            chunk.id: Document(page_content=chunk.text, metadata={**chunk.to_dict(), "row_index": i})
            for i, chunk in enumerate(store.chunks)
        }
        super().__init__(
            embedding_function=BGEEmbeddings(encoder), index=store.faiss,
            docstore=InMemoryDocstore(documents),
            index_to_docstore_id={i: c.id for i, c in enumerate(store.chunks)},
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )

    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None, fetch_k=20, **kwargs):
        requested = filter or {}
        eligible = []
        for i in range(len(self.store.chunks)):
            document = self.docstore.search(self.index_to_docstore_id[i])
            if not isinstance(document, Document):
                raise ValueError("索引文档映射不一致")
            if all(document.metadata.get(key) in (value if isinstance(value, list) else [value])
                   for key, value in requested.items()):
                eligible.append(i)
        if not eligible:
            return []
        matrix = np.ascontiguousarray(self.store.vectors[eligible], dtype="float32")
        subset = faiss.IndexFlatIP(matrix.shape[1])
        subset.add(matrix)
        vector = np.ascontiguousarray([embedding], dtype="float32")
        scores, indices = subset.search(vector, min(k, len(eligible)))
        return [(self.docstore.search(self.index_to_docstore_id[eligible[int(i)]]), float(score))
                for i, score in zip(indices[0], scores[0])]

    def similarity_search_with_score(self, query, k=4, filter=None, fetch_k=20, **kwargs):
        requested = filter or {}
        scope = [value for key in ("company", "period")
                 for value in (requested.get(key, []) if isinstance(requested.get(key, []), list)
                               else [requested[key]]) if value and value not in query]
        vector = self._embed_query(" ".join(scope + [query]))
        return self.similarity_search_with_score_by_vector(vector, k=k, filter=filter, **kwargs)
