"""相关性门控：稠密相似度 + 问题实词覆盖率双阈值。只保留两边都达标的候选。"""


def gate(hits, settings):
    supported = [
        h
        for h in hits
        if h.dense_score >= settings.dense_threshold and h.coverage >= settings.coverage_threshold
    ]
    return supported
