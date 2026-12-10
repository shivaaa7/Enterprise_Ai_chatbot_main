# Milestone 4 Architecture — Enterprise AI Governance Platform

> Status: **Partially implemented.** The governance, safety, evaluation, observability,
> MCP/A2A manifest, and Streamlit dashboard foundations described below are now present.
> The document remains the target architecture for capabilities that are not yet wired
> to live external protocol transports.

---

## 1. Design Principles

1. **Non-destructive extension.** Milestone 3 (`src/research_assistant/*`) is treated
   as a stable, working core. Milestone 4 adds new top-level packages around it;
   it does not rewrite `graph/`, `agents/`, `rag/`, `text_to_sql/`, `memory/`, or
   `vectorstore/`.
2. **Wrap, don't fork.** Governance, safety, evaluation, MCP, and A2A capabilities
   are implemented as *layers* that call into the existing workflow/tools rather
   than duplicating agent logic.
3. **Config artifacts become runtime contracts.** `data/documents/agent_registry.json`,
   `data/documents/mcp_config.json`, `evaluation_dataset.json`, and
    `guardrail_dataset.json` already exist. Milestone 4 promotes the applicable
    artifacts from static metadata to runtime inputs; the Streamlit operator dashboard
    reports manifest/registry availability separately from live transport health.
4. **Everything observable and auditable.** Every new layer emits structured
   events through the existing `research_assistant.logger` and LangSmith tracing
   configured in `research_assistant.config.langsmith`, and additionally writes
   to a new `governance` audit trail.

---

## 2. What Is Reused vs. What Is New

### 2.1 Reused Modules (Milestone 3 → unchanged, consumed by Milestone 4)

| Milestone 3 Module | Reused By (Milestone 4) | Role in Governance Platform |
|---|---|---|
| `graph/workflow.py`, `graph/state.py`, `graph/approval_schemas.py` | `governance/`, `mcp/`, `a2a/` | Core execution engine. Becomes the "workload" that governance wraps, MCP exposes, and A2A can delegate to. |
| `agents/supervisor.py` | `a2a/`, `copilot/` | Supervisor's routing decisions become the point where A2A delegation and Copilot query intents are injected. |
| `agents/researcher.py` | `mcp/`, `evaluation/` | Tool execution results are the payload evaluated for faithfulness/coverage, and exposed as MCP tool responses. |
| `agents/writer.py`, `agents/report_synthesis.py` | `evaluation/`, `governance/` | Final report is the object scored by evaluation harness and stored in the governance audit trail/report registry. |
| `graph/approval_schemas.py` (HITL) | `governance/` | Existing human approval loop becomes the first-class **policy enforcement point** in governance (approve/reject/request_changes decisions become governance audit records). |
| `rag/pipeline.py`, `rag/embeddings.py`, `rag/splitter.py` | `mcp/`, `evaluation/` | Exposed as an MCP tool (`rag` in `mcp_config.json`); retrieval quality is what `evaluation/` scores for faithfulness/grounding. |
| `text_to_sql/service.py` | `mcp/`, `safety/` | Exposed as MCP tool (`text2sql`); existing `SQLValidator` becomes one input to `safety/` SQL-injection/data-exfiltration checks (safety adds guardrails on top, does not replace it). |
| `config/settings.py`, `config/langsmith.py` | All new packages | Single source of environment/config truth and tracing bootstrap; extended (not replaced) with governance/safety/eval settings. |
| `logger.py` | All new packages | Structured JSON logging sink reused for governance audit events, safety verdicts, and evaluation run logs. |
| `memory/redis_memory.py` | `governance/` | Session/episodic memory ownership model reused as the identity boundary for audit trail entries (who ran what, when). |
| `models.py` (strict Pydantic contracts) | All new packages | New packages define their own Pydantic schemas but follow the same `StrictModel` conventions already established. |
| `data/documents/agent_registry.json` | `a2a/` | Promoted from inert metadata to the actual agent capability registry loaded at runtime. |
| `data/documents/mcp_config.json` | `mcp/` | Promoted from inert metadata to the actual MCP server/tool manifest. |
| `data/documents/evaluation_dataset.json`, `data/sqlite/evaluation_dataset.json` | `evaluation/` | Becomes the regression/golden-set fixture loaded by the evaluation harness. |
| `data/documents/guardrail_dataset.json`, `data/sqlite/guardrail_dataset.json` | `safety/` | Becomes the fixture set for guardrail unit/regression tests (prompt injection, PII, jailbreak cases). |
| `tests/` (pytest suite, `pyproject.toml` config) | `github_actions/` | Existing test suite is what CI runs; no test rewrites needed, only wiring into pipelines. |
| `ui/app.py` (Streamlit) | `copilot/` (optional) | Existing UI remains the primary human interface; Copilot is an additional, separate developer/operator-facing surface, not a UI replacement. |

### 2.2 New Modules (Milestone 4)

| New Package | Responsibility | Primary Consumers |
|---|---|---|
| `evaluation/` | Automated quality scoring of agent outputs: retrieval faithfulness, SQL correctness, report/citation quality, confidence-score calibration, and regression testing against `evaluation_dataset.json`. Produces scorecards and pass/fail gates. | `github_actions/` (CI gate), `governance/` (compliance reporting), `copilot/` (ask "why did this fail eval") |
| `safety/` | Guardrail engine for input/output safety: prompt-injection detection, PII/secret detection, jailbreak detection, toxic/unsafe content filtering, SQL-safety policy overlay. Runs against `guardrail_dataset.json` fixtures. | `graph/` (wraps supervisor/researcher/writer boundaries), `mcp/` (validates external tool calls), `governance/` (violation logging) |
| `mcp/` | Model Context Protocol server exposing existing tools (RAG, text2sql, evaluation, guardrails) per `mcp_config.json`, so external MCP-compatible hosts/agents can call this platform's capabilities without importing internal Python. | External AI hosts, `a2a/` (as one transport option), `copilot/` |
| `a2a/` | Agent-to-Agent protocol layer: formalizes `agent_registry.json` into real capability discovery, task delegation contracts, and inter-agent messaging (beyond in-process LangGraph calls), enabling future external/remote agents (e.g., a separate EvaluationAgent service) to participate in workflows. | `graph/` (supervisor delegates to registry-resolved agents), `governance/` (delegation audit) |
| `governance/` | Central policy + audit layer: unifies HITL approval decisions, safety verdicts, evaluation scores, and A2A delegation records into a single audit trail; enforces platform-level policies (who can approve, data access rules, retention); produces compliance/executive governance reports. | `copilot/`, `ui/` (implemented governance dashboard), `github_actions/` (policy-as-code gate) |
| `copilot/` | Developer/operator-facing assistant surface (chat participant / CLI) for querying governance state, evaluation results, and safety incidents, and for scaffolding new agent/tool definitions consistent with platform conventions. | Platform engineers, SRE/compliance operators |
| `github_actions/` | CI/CD workflow definitions: lint (`ruff`)/type-check (`mypy`)/test (`pytest`) on PR, evaluation regression gate (`evaluation/`), guardrail regression gate (`safety/`), dependency/CVE scanning, and build/release pipeline. | Repository CI, `governance/` (build provenance) |

---

## 3. Milestone 4 Target Architecture (Diagram)

```mermaid
flowchart TB
    subgraph Clients["Client Surfaces"]
        UI["Streamlit UI\n(ui/app.py — reused)"]
        CP["copilot/\nDeveloper & Operator Assistant"]
        EXT["External MCP Host /\nExternal Agent"]
    end

    subgraph Gateway["Governance & Safety Gateway (new)"]
        GOV["governance/\nPolicy Engine + Audit Trail"]
        SAFE_IN["safety/\nInput Guardrails\n(prompt injection, PII, jailbreak)"]
    end

    subgraph Orchestration["Orchestration Core (Milestone 3 — reused)"]
        WF["graph/workflow.py\nResearchWorkflow (StateGraph)"]
        SUP["agents/supervisor.py\nSupervisorAgent"]
        RES["agents/researcher.py\nResearcherAgent"]
        WRI["agents/writer.py\nWriterAgent"]
        APP["graph/approval_schemas.py\nHITL Approval Node"]
    end

    subgraph A2AL["a2a/ (new)"]
        REG["Agent Registry\n(from agent_registry.json)"]
        DELE["Task Delegation Contracts"]
    end

    subgraph MCPL["mcp/ (new)"]
        MCPS["MCP Server\n(from mcp_config.json)"]
    end

    subgraph Tools["Tool & Data Layer (Milestone 3 — reused)"]
        RAG["rag/pipeline.py"]
        SQL["text_to_sql/service.py"]
        MEM["memory/redis_memory.py"]
        VEC["vectorstore/sqlite_store.py"]
    end

    subgraph SafetyOut["safety/ (new) — Output Guardrails"]
        SAFE_OUT["Output Guardrails\n(toxicity, hallucination, policy)"]
    end

    subgraph EvalL["evaluation/ (new)"]
        EVAL["Evaluation Harness\n(faithfulness, SQL correctness,\nreport quality) vs evaluation_dataset.json"]
    end

    subgraph CI["github_actions/ (new)"]
        CIJOB["Lint + Type-check + Pytest\n+ Evaluation Gate + Guardrail Gate\n+ CVE Scan"]
    end

    UI --> GOV
    CP --> GOV
    EXT --> MCPS

    GOV --> SAFE_IN
    SAFE_IN --> WF
    MCPS --> SAFE_IN
    MCPS -. exposes .-> RAG
    MCPS -. exposes .-> SQL
    MCPS -. exposes .-> EVAL
    MCPS -. exposes .-> SAFE_OUT

    WF --> SUP
    SUP --> REG
    REG --> DELE
    DELE --> RES
    SUP --> RES
    RES --> RAG
    RES --> SQL
    RES --> MEM
    RAG --> VEC
    RES --> WRI
    WRI --> APP
    APP -->|human decision| GOV

    WRI --> SAFE_OUT
    SAFE_OUT --> EVAL
    EVAL --> GOV

    GOV -->|audit log| GOV
    CIJOB --> EVAL
    CIJOB --> SAFE_OUT
    CIJOB -. gates merge .-> WF

    style Orchestration fill:#eef7ee,stroke:#4a7a4a
    style Tools fill:#eef7ee,stroke:#4a7a4a
    style Gateway fill:#fdf1e6,stroke:#b5651d
    style A2AL fill:#eaf1fb,stroke:#2c5da8
    style MCPL fill:#eaf1fb,stroke:#2c5da8
    style SafetyOut fill:#fdf1e6,stroke:#b5651d
    style EvalL fill:#f5eefb,stroke:#7a4a9a
    style CI fill:#f0f0f0,stroke:#555
```

**Reading the diagram:** green = Milestone 3 (unchanged), orange = safety, blue = MCP/A2A protocol layers, purple = evaluation, grey = CI. Every request — whether from the existing Streamlit UI, the new Copilot surface, or an external MCP host — passes through `governance/` and `safety/` before reaching the untouched LangGraph workflow, and every output passes through output guardrails and evaluation before being marked complete in the audit trail.

---

## 4. Updated Project Structure

```text
milestone_3/
│
├── readme.md
├── pyproject.toml
├── requirements.txt
│
├── docs/
│   └── architecture/
│       └── MILESTONE_4_ARCHITECTURE.md        # this document
│
├── data/                                       # reused as-is
│   ├── documents/
│   │   ├── agent_registry.json                 # now loaded by a2a/
│   │   ├── mcp_config.json                     # now loaded by mcp/
│   │   ├── evaluation_dataset.json             # now loaded by evaluation/
│   │   └── guardrail_dataset.json              # now loaded by safety/
│   └── sqlite/ ...
│
├── src/
│   └── research_assistant/
│       ├── __init__.py
│       │
│       │   # ── Milestone 3 core (unchanged) ──────────────────────────
│       ├── agents/            (supervisor, researcher, writer, report_synthesis, schemas)
│       ├── config/            (settings, langsmith)
│       ├── data_ingestion/
│       ├── database/
│       ├── graph/             (workflow, state, approval_schemas)
│       ├── knowledge_base/
│       ├── memory/            (redis_memory)
│       ├── rag/               (pipeline, embeddings, splitter)
│       ├── text_to_sql/       (service)
│       ├── tools/             (tools, logging, schemas)
│       ├── ui/                (app, components)
│       ├── vectorstore/       (sqlite_store)
│       ├── citations.py
│       ├── competitor_analysis.py
│       ├── confidence.py
│       ├── logger.py
│       ├── models.py
│       ├── sales_analysis.py
│       │
│       │   # ── Milestone 4 additions (implemented and evolving) ──────
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── harness.py          # loads evaluation_dataset.json, runs scoring
│       │   ├── metrics.py          # faithfulness, SQL correctness, citation coverage
│       │   ├── schemas.py          # EvalCase, EvalResult, ScoreCard contracts
│       │   └── reporters.py        # emits scorecards to governance/ and CI
│       │
│       ├── safety/
│       │   ├── __init__.py
│       │   ├── guardrails.py       # loads guardrail_dataset.json, defines rule set
│       │   ├── input_filters.py    # prompt injection / jailbreak / PII detection
│       │   ├── output_filters.py   # toxicity / hallucination / policy filters
│       │   └── schemas.py          # GuardrailVerdict, ViolationRecord contracts
│       │
│       ├── mcp/
│       │   ├── __init__.py
│       │   ├── server.py           # MCP server bootstrap (reads mcp_config.json)
│       │   ├── tool_bindings.py     # maps MCP tool names -> existing tools.tools functions
│       │   └── schemas.py          # MCP request/response contracts
│       │
│       ├── a2a/
│       │   ├── __init__.py
│       │   ├── registry.py         # loads agent_registry.json -> AgentCard objects
│       │   ├── delegation.py       # task delegation / capability negotiation contracts
│       │   └── schemas.py          # AgentCard, DelegationRequest/Response
│       │
│       ├── governance/
│       │   ├── __init__.py
│       │   ├── policy_engine.py    # policy evaluation (who can approve, data access)
│       │   ├── audit_trail.py      # unified audit log (approval + safety + eval + a2a)
│       │   ├── compliance_report.py# executive/compliance report generation
│       │   └── schemas.py          # PolicyRule, AuditEvent contracts
│       │
│       └── copilot/
│           ├── __init__.py
│           ├── assistant.py        # chat/CLI participant for governance queries
│           └── prompts/            # prompt templates for governance Q&A
│
├── github_actions/                 # (mirrors intended .github/workflows/*.yml)
│   ├── ci.yml                      # lint + type-check + pytest
│   ├── evaluation-gate.yml         # runs evaluation/ harness, blocks merge on regression
│   ├── guardrail-gate.yml          # runs safety/ regression suite
│   └── cve-scan.yml                # dependency vulnerability scan
│
└── tests/                          # existing tests unchanged; new test files added per package
    ├── ... (existing 15 files, unchanged)
    ├── test_evaluation.py           # (future) evaluation harness tests
    ├── test_safety.py               # (future) guardrail tests
    ├── test_mcp.py                  # (future) MCP server contract tests
    ├── test_a2a.py                  # (future) registry/delegation tests
    └── test_governance.py           # (future) policy/audit trail tests
```

> Note: `github_actions/` is shown as a top-level design folder per the milestone
> requirement; the eventual executable location for GitHub Actions is
> `.github/workflows/`. The content shown here should be copied there once
> implementation begins.

---

## 5. Module Dependency Diagram

```mermaid
flowchart LR
    subgraph M3["Milestone 3 (reused, unchanged)"]
        direction TB
        MODELS["models.py"]
        SETTINGS["config/settings.py"]
        LOGGER["logger.py"]
        GRAPH["graph/*"]
        AGENTS["agents/*"]
        RAGP["rag/*"]
        T2SQL["text_to_sql/service.py"]
        MEMORY["memory/redis_memory.py"]
        VSTORE["vectorstore/sqlite_store.py"]
        TOOLSPKG["tools/*"]
    end

    subgraph M4["Milestone 4 (new)"]
        direction TB
        EVAL["evaluation/*"]
        SAFETY["safety/*"]
        MCP["mcp/*"]
        A2A["a2a/*"]
        GOV["governance/*"]
        COPILOT["copilot/*"]
    end

    SETTINGS --> EVAL
    SETTINGS --> SAFETY
    SETTINGS --> MCP
    SETTINGS --> A2A
    SETTINGS --> GOV
    LOGGER --> EVAL
    LOGGER --> SAFETY
    LOGGER --> MCP
    LOGGER --> A2A
    LOGGER --> GOV
    MODELS --> EVAL
    MODELS --> SAFETY
    MODELS --> A2A
    MODELS --> GOV

    AGENTS --> EVAL
    GRAPH --> SAFETY
    GRAPH --> A2A
    RAGP --> MCP
    RAGP --> EVAL
    T2SQL --> MCP
    T2SQL --> SAFETY
    TOOLSPKG --> MCP
    MEMORY --> GOV
    VSTORE --> RAGP

    A2A --> GRAPH
    MCP --> SAFETY
    SAFETY --> GRAPH
    EVAL --> GOV
    GOV --> COPILOT
    EVAL --> COPILOT

    style M3 fill:#eef7ee,stroke:#4a7a4a
    style M4 fill:#eaf1fb,stroke:#2c5da8
```

**Dependency rules enforced by this design:**

- Arrows only ever point **from Milestone 3 → Milestone 4**, or **within
  Milestone 4**. Nothing in `src/research_assistant/{graph,agents,rag,text_to_sql,
  memory,vectorstore,tools}` is allowed to import from `evaluation/`, `safety/`,
  `mcp/`, `a2a/`, `governance/`, or `copilot/`. This guarantees Milestone 3 keeps
  working unmodified and untangled even if Milestone 4 packages change.
- `governance/` is the only new package permitted to aggregate state from every
  other new package (it is the audit/compliance sink), but it must not reach
  *into* Milestone 3 internals directly — it only reads what `safety/`,
  `evaluation/`, and `a2a/` report, plus the existing HITL approval events
  already emitted by `graph/approval_schemas.py`.
- `copilot/` only depends on `governance/` and `evaluation/` (read-only query
  surface); it does not call agents or tools directly, preserving a single
  governed entry point.
- `mcp/` and `a2a/` are the only two packages that call into Milestone 3 tool
  functions (`tools/*`, `rag/*`, `text_to_sql/*`) directly, and both must route
  every call through `safety/` input filters first.

---

## 6. Dependency Flow (Request Lifecycle)

```mermaid
sequenceDiagram
    actor User
    participant UI as UI / Copilot
    participant GOV as governance/
    participant SAFE as safety/ (input)
    participant WF as graph/workflow.py (reused)
    participant AG as agents/* (reused)
    participant SAFEOUT as safety/ (output)
    participant EVAL as evaluation/
    participant AUDIT as governance/audit_trail

    User->>UI: submit research query
    UI->>GOV: request(query, identity)
    GOV->>SAFE: check(query)
    SAFE-->>GOV: verdict: allow / block
    GOV->>WF: invoke(query)  %% only if allowed
    WF->>AG: supervisor -> researcher -> writer -> approval (unchanged)
    AG-->>WF: report + HITL decision
    WF-->>GOV: final_report, approval_record
    GOV->>SAFEOUT: check(final_report)
    SAFEOUT-->>GOV: verdict
    GOV->>EVAL: score(final_report, findings)
    EVAL-->>GOV: scorecard
    GOV->>AUDIT: write(query, verdicts, approval, scorecard)
    GOV-->>UI: final_report + governance metadata
    UI-->>User: response
```

---

## 7. Summary of Explanations Requested

- **Reused modules:** the entire Milestone 3 execution core —
  `graph/`, `agents/`, `rag/`, `text_to_sql/`, `memory/`, `vectorstore/`,
  `tools/`, `config/`, `logger.py`, `models.py`, plus the previously inert
  JSON artifacts (`agent_registry.json`, `mcp_config.json`,
  `evaluation_dataset.json`, `guardrail_dataset.json`) which are now activated
  as runtime inputs instead of unused metadata.
- **New modules:** `evaluation/`, `safety/`, `mcp/`, `a2a/`, `governance/`,
  `copilot/`, `github_actions/` — each with a single, non-overlapping
  responsibility as described in section 2.2.
- **Dependency flow:** strictly one-directional from Milestone 3 → Milestone 4
  new packages, with `governance/` as the sole aggregation point and `copilot/`
  as a read-only consumer at the top. No new package modifies or forks
  Milestone 3 source; all integration happens through existing public
  functions/classes (e.g., `create_research_workflow`, `create_agent_tools`,
  `create_text_to_sql_service`, `create_sqlite_store`).

The current Streamlit surface implements the governance dashboard, offline evaluation
quality-gate view, evidence/provenance view, audit trail, and MCP/A2A manifest status.
Interactive evaluation and live external MCP/A2A health remain follow-up work; the UI
labels those states explicitly rather than presenting manifest availability as a live
transport connection.
