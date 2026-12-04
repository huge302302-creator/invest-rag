"""定位本公司现任职务的明确姓名关系，排除签字提示、曾任及外部兼职。"""

import re

ROLES = ("副董事长", "董事会秘书", "法定代表人", "财务负责人", "董事长", "总经理", "总裁")
ROLE = re.compile("|".join(ROLES))
NAME = r"[\u4e00-\u9fff](?:\s*[\u4e00-\u9fff]){1,3}"


def identity_role(question):
    if not re.search(r"是谁|谁是|姓名|名字|叫什么|哪位|何人", question):
        return None
    roles = set(ROLE.findall(re.sub(r"\s+", "", question)))
    return next(iter(roles)) if len(roles) == 1 else None


def facts(text, role):
    position = r"\s*".join(re.escape(c) for c in role)
    patterns = [
        re.compile(r"(?<![\u4e00-\u9fff])(?P<name>" + NAME + r")(?:先生|女士)[，,]\s*"
                   r"(?:现任)?(?:本公司|公司)(?:的)?" + position),
        re.compile(r"(?<![\u4e00-\u9fff])(?P<name>" + NAME + r")(?:先生|女士)[，,]?"
                   r"[^。；;]{0,300}?(?:现任|现担任|现为)(?:本公司|公司)(?:的)?" + position),
        re.compile(r"(?<![\u4e00-\u9fff])(?:本公司|公司)(?:的)?" + position
                   + r"(?:是|为|系|[:：])\s*(?P<name>" + NAME + r")"),
        re.compile(r"(?m)^[ \t]*(?P<name>" + NAME + r")\s+(?:男|女)\s+\d{1,3}\s+"
                   + position + r"(?:[、，,][\u4e00-\u9fff\s]{1,12})?\s+(?:现任|在任)"),
    ]
    return [match for pattern in patterns for match in pattern.finditer(text)]


class PersonnelRows:
    def __init__(self, chunks):
        self.rows: dict[str, dict[int, int]] = {role: {} for role in ROLES}
        pages: dict[tuple, list[int]] = {}
        for i, chunk in enumerate(chunks):
            pages.setdefault((chunk.doc_id, chunk.page, chunk.parent_text or chunk.text), []).append(i)
        for (_, _, text), indices in pages.items():
            compact = re.sub(r"\s+", "", text)
            for role in ROLES:
                if role not in compact:
                    continue
                for match in facts(text, role):
                    for index in indices:
                        if chunks[index].start <= match.end() - 1 < chunks[index].end:
                            priority = 14 if "先生" in match.group() or "女士" in match.group() else 12
                            self.rows[role][index] = max(priority, self.rows[role].get(index, 0))

    def preferred(self, question, eligible):
        role = identity_role(question)
        if role is None:
            return {}
        return {i: self.rows[role][row] for i, row in enumerate(eligible) if row in self.rows[role]}
