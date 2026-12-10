# Text-to-SQL workflow skill

## Purpose
Use this skill for natural-language questions over structured enterprise data.

## Workflow
1. Inspect the available schema without exposing secrets.
2. Generate a typed `SQLQuery` with a stated purpose and parameters.
3. Validate through `SQLValidator` before execution.
4. Execute only one bounded, read-only `SELECT` statement.
5. Return typed columns, rows, row count, and the validated query.
6. Emit structured execution, rejection, or failure telemetry.

## Security rules
- Reject DDL, DML, comments, stacked statements, and empty queries.
- Never interpolate untrusted values into SQL.
- Enforce the configured maximum row count.
- Treat generated SQL as untrusted until validated.
- Do not expose connection strings or sensitive database values in errors.

## Validation
Run `python -m pytest tests/test_text_to_sql.py -q` and the enterprise SQL scenarios.
