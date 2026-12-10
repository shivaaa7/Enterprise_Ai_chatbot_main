"""Safety routing and policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import SafetyAction, SafetyDecision, SafetyFinding


@dataclass(frozen=True)
class SafetyPolicy:
    """Configurable action policy for finding categories and severities."""

    pii_action: SafetyAction = SafetyAction.ESCALATE
    pii_redaction_token: str = "[REDACTED]"
    escalate_at_severity: int = 3


class SafetyRouter:
    """Resolve detector findings into one stable external action."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or SafetyPolicy()

    def route(
        self, findings: list[SafetyFinding], *, policy_name: str = "default"
    ) -> SafetyDecision:
        """Apply precedence: BLOCK, then ESCALATE, then ALLOW."""
        if any(finding.action is SafetyAction.BLOCK for finding in findings):
            action = SafetyAction.BLOCK
        elif any(
            finding.action is SafetyAction.ESCALATE
            or finding.severity >= self.policy.escalate_at_severity
            for finding in findings
        ):
            action = SafetyAction.ESCALATE
        else:
            action = SafetyAction.ALLOW
        return SafetyDecision(action=action, findings=findings, policy=policy_name)


class PolicyEngine:
    """Central policy facade used by input, SQL, and response checks."""

    def __init__(self, router: SafetyRouter | None = None) -> None:
        self.router = router or SafetyRouter()

    def decide(
        self, findings: list[SafetyFinding], *, policy_name: str = "enterprise-default"
    ) -> SafetyDecision:
        return self.router.route(findings, policy_name=policy_name)


__all__ = ["PolicyEngine", "SafetyPolicy", "SafetyRouter"]
