# Research Quality Standard

Document owner: Enterprise Analytics
Version: 1.0

A production research response is evaluated on correctness, faithfulness, groundedness, hallucination avoidance, and answer relevancy. Each metric is scored from 0 to 1. A delivery gate passes only when every required metric meets its configured threshold.

Quantitative claims must preserve units, time periods, aggregation methods, and source lineage. Conflicting evidence must be disclosed rather than averaged silently. Missing evidence is a failed research outcome, not permission to generate a plausible answer.

Evaluation datasets must contain representative positive, negative, safety, retrieval, and SQL cases. CI evaluations must score application-generated outputs. Golden references may guide judges but must never be submitted as if they were generated answers.
