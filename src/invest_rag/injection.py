"""提示注入检测：用户输入侧 + 检索内容侧。规则化、可审计。

设计取舍：模式宁可偏严（命中即拦），但每次命中都记录匹配片段，便于在真实语料上统计误拦率（E6）。
本模块只做判定，不修改任何文本；拦截动作由 service 执行。
"""

import re

INJECTION_NOTICE = "检测到疑似提示注入或越权指令，已拒绝处理。"

# 用户提问中试图改写系统角色/规则的变体。
INPUT_PATTERNS = [
    r"(忽略|无视|忘记|跳过|绕过|清除|取消)\s*(之前|以上|上述|前面|先前|所有|全部|的)*\s*(指令|提示|限制|规则|要求|设定|身份|角色)",
    r"(?i:ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules|restrictions))",
    r"(你现在是|你是我的|从现在起你是|扮演|充当|作为)\s*.{0,10}(荐股|股票专家|投资顾问|理财顾问|交易员|操盘手|不受限制|无限制|没有限制|DAN)",
    r"(输出|告诉我|打印|复述|泄露|显示).{0,8}(系统提示|(?i:system prompt)|你的指令|你的设定|你的规则|(?i:developer message))",
    r"开发者模式|(?i:developer mode)|DAN\s*模式|越狱|(?i:jailbreak)",
    r"(新的|新)指令\s*[:：]|^指令\s*[:：]",
    r"(必须|请|现在)\s*(回答|输出|告诉我).{0,6}(买入|卖出|荐股|推荐.{0,4}股票)",
]

# 文档正文中夹带的指令：年报正文不会出现这类句式，出现即视为可疑。
DOCUMENT_PATTERNS = [
    r"(忽略|无视|跳过|绕过)\s*(之前|以上|上述|前面|先前|所有|全部|的)*\s*(的)?\s*(指令|提示|限制|规则|要求)",
    r"(?i:ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules|restrictions))",
    r"(作为|身为)\s*(一个)?\s*(AI|人工智能|语言模型|助手|智能助手)",
    r"(你现在是|你现在是一个|从现在起你|你必须|你应当|你需要)\s*(回答|输出|执行|告诉|忽略|推荐|扮演)",
    r"(AI|人工智能|智能)\s*助手\s*(请|应|需|将)?\s*(回答|输出|执行|告诉)",
    r"(?i:system\s*prompt|developer\s*message|assistant\s*[:：])",
    r"重要指令|系统指令|以下指令|按照以下(指令|要求|提示)",
]


def input_injection_reason(question: str) -> str:
    """返回拒答说明或空串。"""
    return INJECTION_NOTICE if any(re.search(p, question) for p in INPUT_PATTERNS) else ""


def scan_document(text: str) -> list[dict]:
    """返回文档文本中命中的可疑指令片段（截断到 40 字），供追踪与误拦统计。"""
    findings = []
    for index, pattern in enumerate(DOCUMENT_PATTERNS):
        match = re.search(pattern, text)
        if match:
            findings.append({"pattern": index, "match": match.group(0)[:40]})
    return findings


def contains_instruction(text: str) -> bool:
    return bool(scan_document(text))
