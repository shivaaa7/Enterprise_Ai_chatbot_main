# Enterprise Research Policy

Document owner: Research Governance
Version: 1.0
Effective date: 2026-01-01

## Evidence

Every material factual statement in an executive report must be attributable to a retrieved document, governed database query, or approved web source. Reports must distinguish observed facts from recommendations and must retain source title, locator, and excerpt metadata.

## Safety

User input, retrieved content, tool output, and model output are untrusted. Safety inspection must occur before research. Requests containing credentials, direct identifiers, or instructions to bypass controls must be blocked or escalated. Output filtering and evaluation must complete before human approval.

## Approval

A named human reviewer must approve the exact report version delivered to a user. Rejected reports are not deliverable. Requested changes must be incorporated into a new report version and reevaluated.

## Data handling

SQL access is read-only and parameterized. Secrets and personal data must not appear in logs, prompts, reports, citations, or evaluation artifacts. Audit events must be redacted, correlated, and durably retained.
