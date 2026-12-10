# AI-Powered Multi-Agent Research Assistant

## What this project does

This is an enterprise research assistant that answers business questions (competitor, sales, market, or mixed) automatically. It uses a team of AI agents built with **LangGraph** that plan the work, gather evidence, analyze data, write an executive report, and wait for human approval before delivering the final result.

## How it works (step by step)

1. **Ask a question** — A user types a question into the Streamlit app (e.g. "Compare our top competitors and quarterly sales").
2. **Supervisor plans the work** — The Supervisor agent classifies the question (`competitor`, `sales`, `market`, or `mixed`) and decides which tools are needed.
3. **Memory is checked** — Past conversations, research, and learned facts (episodic + semantic memory) are pulled in for context.
4. **Researcher gathers evidence** — The Researcher agent runs only the tools the Supervisor selected:
   - `web_research` — live web search via Tavily for market/competitor news.
   - `knowledge_base` — RAG search over internal documents (PDF/DOCX/Markdown) stored in a vector database.
   - `competitor_analysis_tool` — ranks competitors, pricing, and threats from CSV data.
   - `sql` — turns questions into safe, read-only SQL queries against SQLite.
   - `sales_analysis_tool` — computes revenue, growth, and top products from sales data.
5. **Evidence is merged and scored** — All results are combined into one structured findings object, duplicates are removed, sources are cited, and a confidence score (capped at 0.95) is calculated based on evidence coverage.
6. **Writer creates the report** — The Writer agent turns the findings into an executive report with summary, insights, risks, recommendations, and references — using real numbers and cited sources, not raw text dumps.
7. **Human approval (HITL)** — The report pauses for human review. If rejected, it goes back to the Writer with feedback; if approved, it moves to delivery.
8. **Report delivered** — The final report, sources, confidence explanation, and logs are shown in Streamlit, and can be downloaded as Markdown or PDF.

```text
User question
   → Supervisor (classify + pick tools)
   → Memory lookup
   → Researcher (web / RAG / SQL / competitor / sales tools)
   → Merge evidence + confidence score + citations
   → Writer (executive report)
   → Human approval (approve / reject)
   → Final report shown in Streamlit (Markdown/PDF)
```

## Agents

| Agent | Job |
|---|---|
| **Supervisor** | Understands the request, builds a plan, picks tools, routes the workflow |
| **Researcher** | Runs web search, RAG retrieval, SQL, competitor and sales analysis |
| **Writer** | Turns findings into an executive-ready report with citations |
| **Approval** | Handles human review, approval, or rejection |

## Data used

- `data/documents/` and `data/sqlite/` — CSVs (products, competitors, sales, pricing) and a SQLite database for structured queries.
- `data/knowledge_base/` (indexed into `data/chroma/`) — internal documents used for RAG retrieval.
- Memory records use local JSON persistence by default; Redis remains an optional scale-out backend.

## Tech stack

- **LangChain / LangGraph** — agent orchestration and workflow state
- **Pydantic** — typed, validated data at every boundary
- **SQLite** — structured data and vector store
- **OpenAI Embeddings** — document retrieval (RAG)
- **Local JSON / Redis** — persistent memory with no external service required by default
- **Streamlit** — user interface
- **LangSmith** — tracing and observability
- **Pytest** — test suite

## Safety and governance

- All input, retrieved content, and tool output are treated as untrusted and checked by a safety/guardrail layer before use.
- SQL is restricted to `SELECT` only — no writes or schema changes.
- Every report requires human approval before it's considered final.
- All agent decisions and tool calls are logged as structured JSON events for auditing.

## Running the project

1. Install dependencies: `pip install -r requirements.txt`
2. Add API keys to `.env` (`OPENAI_API_KEY`, `TAVILY_API_KEY`, etc.)
3. Build the knowledge base index (see `scripts/ingest_datasets.py`).
4. Launch the app: `streamlit run src/research_assistant/ui/app.py` (or the entry point under `src/research_assistant/ui/`).
5. Run tests: `python -m pytest -q`

## Project layout (high level)

```text
src/research_assistant/
├── agents/          # Supervisor, Researcher, Writer, Approval
├── graph/           # LangGraph state and workflow wiring
├── tools/           # web, RAG, SQL, competitor, sales tools
├── rag/, vectorstore/, knowledge_base/   # RAG pipeline
├── text_to_sql/, database/               # SQL generation, validation, execution
├── memory/          # episodic + semantic memory
├── safety/          # guardrails
├── evaluation/      # automated quality scoring
├── mcp/, communication/                  # MCP server + agent messaging
├── governance/      # policy/audit layer
└── ui/              # Streamlit app
tests/                # pytest suite
data/                 # sample datasets, documents, vector store
docs/                 # architecture and compliance docs
```

## More detail

See [docs/architecture/MILESTONE_4_ARCHITECTURE.md](docs/architecture/MILESTONE_4_ARCHITECTURE.md) for the extended governance/evaluation/safety architecture, and [data/sample_executive_report.md](data/sample_executive_report.md) for an example generated report.
