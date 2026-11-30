"""稠密层：在预过滤后的子集上建临时 FAISS 索引做向量召回（避免 post-filter 丢失候选）。"""

import faiss
import numpy as np


def passage_text(chunk):
    """精排输入：命中的子块本身（父文档太长，512 token 截断后反而丢失命中位置）。"""
    return f"{chunk.company} {chunk.period} {chunk.title} {chunk.section}\n{chunk.text}"


def dense_search(store, encoder, eligible, query, scope, count):
    matrix = np.ascontiguousarray(store.vectors[eligible], dtype="float32")
    subindex = faiss.IndexFlatIP(matrix.shape[1])
    subindex.add(matrix)
    qvector = encoder.encode([" ".join(scope + [query])], query=True)
    _, dense_order = subindex.search(qvector, count)
    return matrix, qvector, matrix @ qvector[0], list(map(int, dense_order[0]))
