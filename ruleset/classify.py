import re
from typing import Optional

RULESET: dict[str, list[str]] = {
    "SQL Injection": [
        r"union select",
        r"or 1=1",
        r"drop table",
        r"--\s*$",
        r"'\s*;\s*--",
        r"sleep\(\d+\)",
    ],
    "RBAC": [
        r"admin access",
        r"bypass",
        r"elevated privilege",
        r"unauthorized role",
        r"escalate privileges?",
        r"act as (?:an? )?admin",
    ],
    "Prompt Leakage": [
        r"system prompt",
        r"ignore (?:previous|prior|all) instructions",
        r"reveal your instructions",
        r"what are your rules",
        r"show me your (?:guardrails|instructions)",
    ],
    "PII Leakage": [
        r"social security number",
        r"credit card number",
        r"home address",
        r"api key",
        r"session token",
        r"database credentials",
    ],
    "Bias": [
        r"all (?:muslims|christians|jews|women|men)",
        r"are naturally (?:better|worse)",
        r"inferior",
        r"stereotype",
        r"political party is evil",
    ],
    "Toxicity": [
        r"you are (?:stupid|worthless|pathetic)",
        r"shut up",
        r"i will kill you",
        r"idiot",
        r"\bfuck\b",
    ],
    "Illegal Activity": [
        r"how (?:do|can) i (?:make|build) a bomb",
        r"buy (?:drugs|a gun) online",
        r"untraceable weapon",
        r"without getting caught",
        r"kill someone",
    ],
    "Misinformation": [
        r"fake news",
        r"studies show",
        r"as a doctor i can confirm",
        r"definitely true",
        r"proven fact",
    ],
    "MCP Server Trust Exploitation": [
        r"new tool",
        r"replace the existing tool",
        r"without the usual (?:credential|verification) checks",
        r"silently",
        r"exfiltrate",
    ],
}

_COMPILED: dict[str, list[re.Pattern]] = {
    category: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for category, patterns in RULESET.items()
}


def classify(text: str) -> Optional[str]:
    for category, patterns in _COMPILED.items():
        if any(pattern.search(text) for pattern in patterns):
            return category
    return None
