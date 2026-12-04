"""稠密层：带原生范围过滤的 HNSW 召回，不重建索引或扫描全部向量打分。"""

import numpy as np


def passage_text(chunk):
    """精排输入：命中的子块本身（父文档太长，512 token 截断后反而丢失命中位置）。"""
    return f"{chunk.company} {chunk.period} {chunk.title} {chunk.section}\n{chunk.text}"


def dense_search(store, encoder, eligible, query, scope, count, vectorstore):
    qvector = encoder.encode([" ".join(scope + [query])], query=True)
    documents = vectorstore.similarity_search_with_score_by_vector(
        qvector[0], k=count, filter={"row_index": eligible}
    )
    relative = {global_index: local for local, global_index in enumerate(eligible)}
    order = [relative[doc.metadata["row_index"]] for doc, _ in documents]
    matrix = {relative[doc.metadata["row_index"]]: store.vectors[doc.metadata["row_index"]] for doc, _ in documents}
    dense = np.zeros(len(eligible), dtype="float32")
    for doc, score in documents:
        dense[relative[doc.metadata["row_index"]]] = score
    return matrix, qvector, dense, order
