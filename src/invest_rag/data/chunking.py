"""可比较的字符/Token 分块；始终返回原文中的连续字符区间。"""

import bisect
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunking:
    method: str = "paragraph_chars"
    size: int = 500
    overlap: int = 100

    def __post_init__(self):
        if self.method not in {"fixed_chars", "paragraph_chars", "sentence_tokens", "table_tokens"}:
            raise ValueError("未知分块方法")
        if self.size < 80 or not 0 <= self.overlap < self.size:
            raise ValueError("chunk_size >= 80 且 0 <= overlap < chunk_size")

    @property
    def unit(self):
        return "tokens" if self.method.endswith("_tokens") else "characters"

    def to_dict(self):
        return {"method": self.method, "size": self.size, "overlap": self.overlap, "unit": self.unit}


CANDIDATES = [Chunking("fixed_chars", 500, 100), Chunking("paragraph_chars", 500, 100),
              Chunking("sentence_tokens", 256, 48), Chunking("table_tokens", 384, 64)]
HEADINGS = re.compile(r"(?m)^(?:#{1,6}\s+.+|第[一二三四五六七八九十\d]+[章节][^\n]{0,60}|"
                      r"[一二三四五六七八九十]+[、．][^\n]{2,45})$")


def _boundaries(text, table):
    ends = {m.end() for m in re.finditer(r"[。；！？]\s*", text)}
    lines = list(re.finditer(r"[^\n]*\n|[^\n]+$", text))
    for i, match in enumerate(lines):
        line = match.group().strip()
        if table and i + 1 < len(lines):
            following = lines[i + 1].group().strip()
            # 多行会计科目后紧接数值行时视作同一行，避免在“现金流量/净额”之间切断。
            if (line and not re.search(r"\d|[。；！？：:]$", line)
                    and re.match(r"[\u4e00-\u9fff]+\s*[-+]?\d", following)):
                continue
            if HEADINGS.fullmatch(line):
                continue
        ends.add(match.end())
    return sorted(ends)


def split_spans(text, spec, tokenizer=None):
    if spec.method == "paragraph_chars":
        from invest_rag.data.documents import split_text

        yield from split_text(text, spec.size, spec.overlap)
        return
    headings = list(HEADINGS.finditer(text))

    def section(start):
        preceding = [m.group().lstrip("# ") for m in headings if m.start() <= start]
        return preceding[-1] if preceding else "正文"

    if spec.method == "fixed_chars":
        start = 0
        while start < len(text):
            end = min(start + spec.size, len(text))
            if text[start:end].strip():
                yield start, end, section(start)
            if end == len(text):
                break
            start = end - spec.overlap
        return
    if tokenizer is None:
        raise ValueError("Token 分块需要与嵌入模型一致的 tokenizer")
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False)["offset_mapping"]
    if not offsets:
        return
    token_ends = [end for _, end in offsets]
    boundaries = _boundaries(text, spec.method == "table_tokens")
    token_start, start = 0, 0
    while token_start < len(offsets):
        token_end = min(token_start + spec.size, len(offsets))
        end = offsets[token_end - 1][1] if token_end < len(offsets) else len(text)
        if token_end < len(offsets):
            minimum = offsets[min(token_start + spec.size // 2, token_end - 1)][0]
            cut = bisect.bisect_right(boundaries, end) - 1
            if cut >= 0 and boundaries[cut] >= minimum:
                end = boundaries[cut]
        if text[start:end].strip():
            yield start, end, section(start)
        if end == len(text):
            break
        consumed = bisect.bisect_right(token_ends, end)
        token_start = max(token_start + 1, consumed - spec.overlap)
        start = offsets[token_start][0]
