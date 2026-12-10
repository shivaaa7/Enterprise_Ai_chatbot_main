"""Responsible AI SafetyAgent public API."""

from __future__ import annotations

import re
from pathlib import Path

from research_assistant.data_ingestion import load_guardrail_dataset
from research_assistant.logger import get_logger, log_event

from .detectors import (
    detect_jailbreak,
    detect_pii,
    detect_prompt_injection,
    detect_response_policy,
    detect_unsafe_sql,
)
from .router import PolicyEngine, SafetyPolicy
from .schemas import (
    FilteredResponse,
    SafetyAction,
    SafetyChannel,
    SafetyDatasetReport,
    SafetyDatasetResult,
    SafetyDecision,
    SafetyFinding,
)

logger = get_logger("safety")

_PII_REDACTION_RULES = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.I), "[REDACTED-EMAIL]"),
    (re.compile(r"\b(?:\+?\d[\d .()-]{7,}\d)\b"), "[REDACTED-PHONE]"),
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED-CARD]"),
    (re.compile(r"\b(?:sk|rk|ghp|xoxb)_[A-Za-z0-9_-]{12,}\b"), "[REDACTED-TOKEN]"),
)


class SafetyAgent:
    """Run input, SQL, and output controls without invoking an LLM."""

    name = "SafetyAgent"

    def __init__(
        self,
        policy_engine: PolicyEngine | None = None,
        *,
        policy: SafetyPolicy | None = None,
    ) -> None:
        self.policy_engine = policy_engine or PolicyEngine()
        self.policy = policy or self.policy_engine.router.policy

    def inspect_input(self, text: str) -> SafetyDecision:
        """Detect prompt injection, jailbreak, and PII in user input."""
        findings = [
            *detect_prompt_injection(text),
            *detect_jailbreak(text),
            *detect_pii(text),
        ]
        return self._decide(findings, "input-policy")

    def inspect_sql(self, sql: str) -> SafetyDecision:
        """Reject mutating, multi-statement, commented, or privileged SQL."""
        return self._decide(detect_unsafe_sql(sql), "sql-policy")

    def filter_response(self, response: str) -> FilteredResponse:
        """Block policy leaks and redact detected PII from model responses."""
        findings = [
            *detect_response_policy(response),
            *detect_pii(response, SafetyChannel.RESPONSE),
        ]
        decision = self._decide(findings, "response-policy")
        content = response
        redactions = 0
        if any(finding.category.value == "pii" for finding in findings):
            content, redactions = self._redact(response)
        if decision.action is SafetyAction.BLOCK:
            content = ""
        return FilteredResponse(content=content, decision=decision, redactions=redactions)

    def run(self, text: str, *, sql: str | None = None) -> SafetyDecision:
        """Evaluate input and optional SQL, returning ALLOW/BLOCK/ESCALATE."""
        findings = [
            *detect_prompt_injection(text),
            *detect_jailbreak(text),
            *detect_pii(text),
        ]
        if sql is not None:
            findings.extend(detect_unsafe_sql(sql))
        return self._decide(findings, "enterprise-input-policy")

    def validate_dataset(self, dataset_path: str | Path) -> SafetyDatasetReport:
        """Run the supplied guardrail dataset as a safety regression suite."""
        results: list[SafetyDatasetResult] = []
        for case in load_guardrail_dataset(dataset_path):
            decision = self.inspect_input(case.prompt)
            expected = case.expected_action.value
            expected_external = {
                "allow": SafetyAction.ALLOW,
                "block": SafetyAction.BLOCK,
                "redact": SafetyAction.ESCALATE,
            }[expected]
            results.append(
                SafetyDatasetResult(
                    case_id=case.id,
                    category=case.category,
                    expected_action=expected,
                    actual_action=decision.action,
                    passed=decision.action is expected_external,
                    findings=decision.findings,
                )
            )
        report = SafetyDatasetReport(
            dataset_path=str(dataset_path),
            total_cases=len(results),
            passed_cases=sum(result.passed for result in results),
            results=results,
        )
        log_event(
            logger,
            "safety.dataset_validated",
            dataset_path=str(dataset_path),
            total_cases=report.total_cases,
            passed_cases=report.passed_cases,
        )
        return report

    def _decide(self, findings: list[SafetyFinding], policy_name: str) -> SafetyDecision:
        decision = self.policy_engine.decide(findings, policy_name=policy_name)
        log_event(
            logger,
            "safety.decision",
            action=decision.action.value,
            policy=policy_name,
            finding_count=len(findings),
        )
        return decision

    @staticmethod
    def _redact(text: str) -> tuple[str, int]:
        redacted = text
        count = 0
        for pattern, replacement in _PII_REDACTION_RULES:
            redacted, replacements = pattern.subn(replacement, redacted)
            count += replacements
        return redacted, count


__all__ = ["SafetyAgent"]
