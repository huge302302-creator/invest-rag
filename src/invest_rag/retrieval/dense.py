"""稠密层：在预过滤后的子集上建临时 FAISS 索引做向量召回（避免 post-filter 丢失候选）。"""

import numpy as np


def passage_text(chunk):
    """精排输入：命中的子块本身（父文档太长，512 token 截断后反而丢失命中位置）。"""
    return f"{chunk.company} {chunk.period} {chunk.title} {chunk.section}\n{chunk.text}"


def dense_search(store, encoder, eligible, query, scope, count, vectorstore):
    matrix = np.ascontiguousarray(store.vectors[eligible], dtype="float32")
    qvector = encoder.encode([" ".join(scope + [query])], query=True)
    documents = vectorstore.similarity_search_with_score_by_vector(
        qvector[0], k=count, filter={"row_index": eligible}
    )
    relative = {global_index: local for local, global_index in enumerate(eligible)}
    order = [relative[doc.metadata["row_index"]] for doc, _ in documents]
    return matrix, qvector, matrix @ qvector[0], order
