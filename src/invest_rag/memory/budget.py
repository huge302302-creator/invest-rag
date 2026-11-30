"""字符预算滑窗：无 tokenizer 依赖，用字符数做预算单位（中文 1 字约 1 token 量级，只做相对控制）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from invest_rag.memory.session import Turn


class Budget:
    def __init__(self, max_chars=800, keep_last=4):
        if max_chars < 200 or keep_last < 1:
            raise ValueError("max_chars >= 200 且 keep_last >= 1")
        self.max_chars = max_chars
        self.keep_last = keep_last

    def split(self, turns):
        """返回 (窗口内保留的轮次, 需要压缩的旧轮次)。窗口至少保留最近 keep_last 轮，即使超预算。"""
        if not turns:
            return [], []
        kept: list[Turn] = []
        used = 0
        for turn in reversed(turns):
            size = turn.chars()
            if kept and (used + size > self.max_chars or len(kept) >= self.keep_last):
                break
            kept.insert(0, turn)
            used += size
        return kept, turns[: len(turns) - len(kept)]
