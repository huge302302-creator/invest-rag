"""多样性层：MMR 相关性-冗余权衡 + 近重复去重。"""

from invest_rag.retrieval.lexical import tokens


def near_duplicate(a, b):
    if a.id == b.id or a.text.strip() == b.text.strip():
        return True
    if a.doc_id == b.doc_id and a.page == b.page:
        common = max(0, min(a.end, b.end) - max(a.start, b.start))
        if common / max(1, min(a.end - a.start, b.end - b.start)) >= 0.3:
            return True
    at, bt = set(tokens(a.text)), set(tokens(b.text))
    return len(at & bt) / max(1, len(at | bt)) >= 0.87


def select_diverse(ranked, relevance, matrix, chunks, mmr_lambda, limit):
    normalized = {
        i: (relevance[i] - min(relevance.values()))
        / max(max(relevance.values()) - min(relevance.values()), 1e-8)
        for i in relevance
    }
    selected: list[int] = []
    while ranked and len(selected) < limit:
        if not selected:
            best = ranked[0]
        else:
            best = max(
                ranked,
                key=lambda i: (
                    mmr_lambda * normalized[i]
                    - (1 - mmr_lambda) * max(float(matrix[i] @ matrix[j]) for j in selected)
                ),
            )
        ranked.remove(best)
        if not any(near_duplicate(chunks[best], chunks[j]) for j in selected):
            selected.append(best)
    return selected
