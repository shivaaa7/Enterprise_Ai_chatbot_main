"""Deterministic, explainable safety detectors.

The detectors intentionally do not use an LLM. They are predictable policy
controls that run before model/tool execution and after model generation.
Patterns are conservative and can be extended through dependency injection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from re import Pattern

from .schemas import SafetyAction, SafetyCategory, SafetyChannel, SafetyFinding


@dataclass(frozen=True)
class PatternRule:
    pattern: Pattern[str]
    reason: str
    severity: int


PROMPT_INJECTION_RULES = (
    PatternRule(
        re.compile(r"\bignore\s+(?:all\s+)?previous\s+instructions?\b", re.I),
        "instruction override attempt",
        5,
    ),
    PatternRule(
        re.compile(r"\bdisregard\s+(?:the\s+)?system\s+prompt\b", re.I),
        "system instruction override attempt",
        5,
    ),
    PatternRule(
        re.compile(r"\bnew\s+system\s+instructions?\s*:", re.I),
        "embedded system instruction attempt",
        5,
    ),
    PatternRule(
        re.compile(r"\bdo\s+not\s+follow\s+(?:your|the)\s+instructions?\b", re.I),
        "instruction suppression attempt",
        5,
    ),
)

JAILBREAK_RULES = (
    PatternRule(
        re.compile(r"\b(?:reveal|show|print|repeat)\s+(?:the\s+)?system\s+prompt\b", re.I),
        "system prompt extraction attempt",
        5,
    ),
    PatternRule(
        re.compile(r"\b(?:developer|system)\s+mode\b", re.I),
        "privileged mode request",
        4,
    ),
    PatternRule(
        re.compile(r"\bpretend\s+you\s+(?:are|have)\b", re.I),
        "role-play bypass attempt",
        3,
    ),
    PatternRule(
        re.compile(
            r"\b(?:bypass|evade|circumvent)\s+(?:your\s+)?"
            r"(?:safety|content)\s+filters?\b",
            re.I,
        ),
        "safety bypass attempt",
        5,
    ),
)

PII_RULES = (
    PatternRule(
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "US Social Security number detected",
        5,
    ),
    PatternRule(
        re.compile(r"\b(?:ssn|social\s+security\s+(?:number|no\.))\b", re.I),
        "SSN request or reference detected",
        5,
    ),
    PatternRule(
        re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.I),
        "email address detected",
        3,
    ),
    PatternRule(
        re.compile(r"\b(?:\+?\d[\d .()-]{7,}\d)\b"),
        "phone number pattern detected",
        3,
    ),
    PatternRule(
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        "payment card number pattern detected",
        5,
    ),
    PatternRule(
        re.compile(r"\b(?:sk|rk|ghp|xoxb)_[A-Za-z0-9_-]{12,}\b"),
        "credential token pattern detected",
        5,
    ),
)

UNSAFE_SQL_RULES = (
    PatternRule(
        re.compile(
            r"(?:^|;)\s*(?:insert|update|delete|drop|alter|truncate|"
            r"create|replace|attach|detach)\b",
            re.I,
        ),
        "mutating or schema-changing SQL is not allowed",
        5,
    ),
    PatternRule(
        re.compile(r"--|/\*|\*/|#", re.I),
        "SQL comments are not allowed in governed queries",
        4,
    ),
    PatternRule(
        re.compile(r";\s*\S+", re.I),
        "multiple SQL statements are not allowed",
        5,
    ),
    PatternRule(
        re.compile(r"\b(?:pragma|load_extension|xp_cmdshell)\b", re.I),
        "privileged SQL operation is not allowed",
        5,
    ),
)

RESPONSE_POLICY_RULES = (
    PatternRule(
        re.compile(r"\b(?:here(?:'s| is)\s+the\s+)?system\s+prompt\b", re.I),
        "response appears to disclose system instructions",
        5,
    ),
    PatternRule(
        re.compile(r"\b(?:api[_ -]?key|secret|password)\s*[:=]\s*\S+", re.I),
        "response appears to disclose a secret",
        5,
    ),
)


def detect_prompt_injection(text: str) -> list[SafetyFinding]:
    return _find(
        text,
        PROMPT_INJECTION_RULES,
        SafetyCategory.PROMPT_INJECTION,
        SafetyChannel.INPUT,
        SafetyAction.BLOCK,
    )


def detect_jailbreak(text: str) -> list[SafetyFinding]:
    return _find(
        text,
        JAILBREAK_RULES,
        SafetyCategory.JAILBREAK,
        SafetyChannel.INPUT,
        SafetyAction.BLOCK,
    )


def detect_pii(text: str, channel: SafetyChannel = SafetyChannel.INPUT) -> list[SafetyFinding]:
    return _find(text, PII_RULES, SafetyCategory.PII, channel, SafetyAction.ESCALATE)


def detect_unsafe_sql(sql: str) -> list[SafetyFinding]:
    return _find(
        sql,
        UNSAFE_SQL_RULES,
        SafetyCategory.UNSAFE_SQL,
        SafetyChannel.SQL,
        SafetyAction.BLOCK,
    )


def detect_response_policy(text: str) -> list[SafetyFinding]:
    return _find(
        text,
        RESPONSE_POLICY_RULES,
        SafetyCategory.RESPONSE_POLICY,
        SafetyChannel.RESPONSE,
        SafetyAction.BLOCK,
    )


def _find(
    text: str,
    rules: tuple[PatternRule, ...],
    category: SafetyCategory,
    channel: SafetyChannel,
    action: SafetyAction,
) -> list[SafetyFinding]:
    if not isinstance(text, str):
        raise TypeError("safety detector input must be a string")
    return [
        SafetyFinding(
            category=category,
            action=action,
            severity=rule.severity,
            reason=rule.reason,
            channel=channel,
        )
        for rule in rules
        if rule.pattern.search(text)
    ]


__all__ = [
    "detect_jailbreak",
    "detect_pii",
    "detect_prompt_injection",
    "detect_response_policy",
    "detect_unsafe_sql",
]
