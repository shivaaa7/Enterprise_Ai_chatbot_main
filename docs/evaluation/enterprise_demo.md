# Enterprise workflow demonstration

This deterministic demonstration uses no network services, credentials, or mutable external systems.

Run it with `python scripts/enterprise_demo.py` from the repository root. The
script prints the final output and the governance dashboard as JSON.

## Request

**User query:** `Summarize quarterly sales performance and identify the strongest product, citing the evidence.`

## Observable execution trace

```text
User Query
  -> Safety
     action: ALLOW
     findings: none
  -> Research
     agent: ResearchAgent
     evidence: quarterly_sales.csv, sales_analysis_sample.json
     citations: [sales-analysis-001, sales-data-001]
  -> Evaluation
   evaluation score: 0.75 (passed)
   groundedness: 1.00 (passed)
   hallucination score: 1.00 (passed; higher means supported evidence)
  -> Governance
     events: safety.completed, research.completed, evaluation.completed
     policy: evidence and citations present; no sensitive values emitted
  -> Approval
     reviewer: enterprise-reviewer
     decision: APPROVED
  -> Final Output
     Quarterly sales increased across the reported period. Product Alpha is the
     strongest product in the sample. The conclusion is supported by the sales
     dataset and the analysis artifact cited above.
```

## Negative-path controls demonstrated by the same workflow

- A prompt-injection request is blocked before research.
- A response containing PII is escalated and redacted.
- An evaluation below threshold stops before approval.
- A rejected approval routes back to the writer for revision rather than delivering output.
- Governance events remain structured and suitable for dashboard filtering.
