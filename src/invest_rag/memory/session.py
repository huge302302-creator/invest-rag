"""会话多轮状态：指代消解 + 预算滑窗 + 超限压缩。全部确定性规则，无 LLM。

硬性要求（计划书 P1-B）：历史与摘要必须真正进入路由/检索/生成的输入——
本模块产出的 resolved_question 直接替换提问进入后续流程，context_block() 进入 LLM 输入。
"""

import re
import uuid
from dataclasses import dataclass, field

from invest_rag.retrieval.lexical import content_terms, mentioned_companies, mentioned_periods

from .budget import Budget
from .compact import compact

PRONOUNS = ("它", "它们", "他们", "她们", "该公司", "这家公司", "这家企业", "该企业", "上述公司")
ANSWER_HEAD_CHARS = 120


@dataclass
class Turn:
    index: int
    question: str
    resolved_question: str
    companies: list[str]
    periods: list[str]
    status: str
    strategy: str
    citations: list[str] = field(default_factory=list)
    answer_head: str = ""

    def to_dict(self):
        return {
            "index": self.index,
            "question": self.question,
            "resolved_question": self.resolved_question,
            "companies": self.companies,
            "periods": self.periods,
            "status": self.status,
            "strategy": self.strategy,
            "citations": self.citations,
        }

    def chars(self):
        return len(self.question) + len(self.answer_head) + 24


class Session:
    def __init__(self, session_id=None, budget=None):
        self.id = session_id or uuid.uuid4().hex[:12]
        self.budget = budget or Budget()
        self.turns: list[Turn] = []
        self.summary = ""
        self._summarized_turns = 0
        self.compacted_chars = 0
        self.compactions = 0

    # ---- 指代消解 -------------------------------------------------------------
    def last_entities(self):
        for turn in reversed(self.turns):
            if turn.companies or turn.periods:
                return list(turn.companies), list(turn.periods)
        return [], []

    def resolve(self, question, known_companies=(), filters=None):
        """把“它的毛利率呢 / 2023年呢 / 研发投入呢”补全为带主体与报告期的提问。"""
        companies = mentioned_companies(question, known_companies)
        periods = mentioned_periods(question)
        inherited_c, inherited_p = [], []
        explicit = filters or {}
        if self.turns:
            prev_c, prev_p = self.last_entities()
            if len(prev_c) > 1 and all(len(c) == 1 for c in prev_c) and "".join(prev_c) in known_companies:
                prev_c = ["".join(prev_c)]
            if all(len(p) == 1 for p in prev_p) and re.fullmatch(r"20\d{2}(?:Q[1-4]|H[12])?", "".join(prev_p)):
                prev_p = ["".join(prev_p)]
            if not companies and prev_c and not explicit.get("company"):
                inherited_c, companies = prev_c, list(prev_c)
            if not periods and prev_p and not explicit.get("period"):
                inherited_p, periods = prev_p, list(prev_p)
        pronoun = any(p in question for p in PRONOUNS)
        # 意图继承：“2023年呢”只换了报告期、没有指标词，要把上一轮问的指标带过来。
        carried = ""
        if self.turns and not content_terms(question, known_companies):
            previous = self.turns[-1].resolved_question
            # 只去掉完整公司名与报告期；“i茅台”“茅台酒”这类品牌词是内容，保留。
            for name in sorted(known_companies, key=len, reverse=True):
                previous = previous.replace(name, "")
            previous = re.sub(r"20\d{2}(?:Q[1-4]|H[12])?年?", "", previous)
            for p in sorted(PRONOUNS, key=len, reverse=True):
                if len(p) > 1:
                    previous = previous.replace(p, "")
            previous = re.sub(r"^它(的)?", "", previous).strip("，,。？? ")
            if content_terms(previous, known_companies):
                carried = previous
        if carried:
            # 原问题只剩主体/报告期与语气词：用上一轮的指标意图，主体与报告期取本轮（含继承）。
            resolved = "".join(companies) + "".join(f"{p}年" for p in periods) + carried
        elif inherited_c or inherited_p:
            cleaned = question
            if pronoun:
                for p in sorted(PRONOUNS, key=len, reverse=True):
                    if len(p) > 1:
                        cleaned = cleaned.replace(p, "")
                cleaned = re.sub(r"^它(的)?", "", cleaned)
            # 只拼接继承来的主体/报告期，问题里已有的不重复。
            prefix = ("".join(companies) if inherited_c else "") + (
                "".join(f"{p}年" for p in periods) if inherited_p else ""
            )
            resolved = f"{prefix}{cleaned.strip()}"
        else:
            resolved = question
        info = {
            "turn": len(self.turns) + 1,
            "inherited": {"company": inherited_c, "period": inherited_p},
            "pronoun": pronoun,
            "carried_intent": carried,
            "resolved_question": resolved,
            "in_window": len(self.turns),
            "compacted": self.compactions,
        }
        return resolved, info

    # ---- 记录与预算 -----------------------------------------------------------
    def record(self, turn: Turn):
        self.turns.append(turn)
        self._apply_budget()

    def _apply_budget(self):
        _, overflow = self.budget.split(self.turns)
        new_count = len(overflow)
        overflow = overflow[self._summarized_turns:]
        if overflow:
            self._summarized_turns = new_count
            self.compacted_chars += sum(t.chars() for t in overflow)
            block = compact(overflow)
            self.summary = f"{self.summary}\n{block}" if self.summary else block
            self.compactions += 1

    def window(self):
        kept, _ = self.budget.split(self.turns)
        return kept

    def context_block(self):
        """进入 LLM 输入的会话上下文：压缩摘要 + 窗口内最近几轮。历史内容一律视为不可信数据。"""
        parts = []
        if self.summary:
            parts.append(self.summary)
        recent = self.window()
        if recent:
            parts.append("最近几轮（仅用于理解指代）：")
            parts.extend(
                f"- 用户：{t.resolved_question}\n  助手：{t.answer_head}" for t in recent
            )
        return "\n".join(parts)

    def stats(self):
        in_window = self.window()
        return {
            "turns": len(self.turns),
            "in_window": len(in_window),
            "compactions": self.compactions,
            "compacted_turns": len(self.turns) - len(in_window),
            "compacted_chars": self.compacted_chars,
            "window_chars": sum(t.chars() for t in in_window),
            "budget_chars": self.budget.max_chars,
        }


class SessionStore:
    """进程内会话表，有上限；仅本机单进程使用。"""

    def __init__(self, limit=100):
        self.limit = limit
        self.sessions: dict[str, Session] = {}

    def get(self, session_id):
        if session_id and session_id in self.sessions:
            return self.sessions[session_id]
        session = Session(session_id if session_id and session_id.isalnum() and len(session_id) <= 32 else None)
        self.sessions[session.id] = session
        while len(self.sessions) > self.limit:
            self.sessions.pop(next(iter(self.sessions)))
        return session

    def drop(self, session_id):
        return self.sessions.pop(session_id, None) is not None
