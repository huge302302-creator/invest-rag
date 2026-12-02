"""三态评价包装既有受限工具；错误证据丢弃，歧义证据等待网页补证。"""

from invest_rag.core.budget import BudgetExceeded
from invest_rag.tools.calculator import number_catalog
from invest_rag.tools.registry import ToolRegistry


class CorrectiveToolRegistry(ToolRegistry):
    def __init__(self, service, model, notify=None):
        super().__init__(service, model, notify)
        self.web_attempts: set[tuple[str, str]] = set()
        self.assessments: list[dict] = []

    def execute(self, action, arguments, state):
        if action.tool == "web_search":
            pair = (arguments.company, arguments.period)
            if pair in self.web_attempts:
                raise BudgetExceeded("corrective_web_retry_limit")
            self.web_attempts.add(pair)
        if action.tool == "calculator":
            numbers = {n["id"]: n for n in number_catalog(state["hits"])}
            for operand in [arguments.left, arguments.right]:
                if operand in numbers:
                    hit = state["hits"][numbers[operand]["source"] - 1]
                    if self.model.grades.get(hit.chunk.id) != "correct":
                        raise ValueError("计算操作数来源尚未通过correct检索评价")
        result = super().execute(action, arguments, state)
        if action.tool not in {"report_search", "web_search"}:
            return result
        hits = result["hits"]
        try:
            grades = self.model.grade(arguments.question, hits, state["budget"], state["question"]) if hits else {}
            if (not isinstance(grades, dict) or set(grades) != {h.chunk.id for h in hits}
                    or any(not isinstance(g, str) or g not in {"correct", "ambiguous", "incorrect"} for g in grades.values())):
                raise ValueError("检索评价映射无效")
        except ValueError:
            state["model_events"].append({"purpose": "retrieval_evaluation", "validation_failed": True})
            raise
        self.model.grades.update(grades)
        quality = {"grade": "correct" if "correct" in grades.values() else "ambiguous" if "ambiguous" in grades.values() else "incorrect",
                   "candidates": [{"id": key, "grade": value} for key, value in grades.items()]}
        state["model_events"].append({"purpose": "retrieval_evaluation", "validation_failed": False, "grade": quality["grade"]})
        result["retrieval_quality"] = quality
        result["assessment_snapshot"] = [h.to_dict() for h in hits]
        # 模糊证据保留在审计快照，未确认前不占最终引用槽位。
        result["hits"] = [h for h in hits if grades[h.chunk.id] == "correct"]
        self.assessments.append({"tool": action.tool, **quality})
        state["trace"].step("retrieval_evaluation", tool=action.tool, **quality)
        state["trace"].step("knowledge_refinement", method="continuous_original_window", max_chars=600,
                            retained=len(result["hits"]), discarded=len(hits) - len(result["hits"]))
        return result
