# IT Ops Copilot

IT Ops Copilot is an existing ticket-management application extended with
retrieval-augmented generation (RAG), grounded analytics, ticket assistance,
and a bounded conversational agent. It combines a FastAPI backend, a
Streamlit interface, SQLite/SQLAlchemy ticket storage, and a persistent Chroma
vector index.

## Core principle

> **Python computes, the LLM explains.**

Counts, filters, date ranges, resolution-time statistics, and charts are
computed by Python using the ticket database and analytics functions. The LLM
receives compact, masked, structured context. It does not write or execute SQL,
invent metrics, or draw charts. LLM-generated ticket answers are constrained to
retrieved evidence and citations; uncertain evidence is identified.

## Features

- **Existing ticket management and dashboard:** create, search, update, and
  remove tickets; view operational metrics in the Streamlit dashboard.
- **RAG:** hybrid ticket retrieval combines Chroma similarity with lexical
  relevance and SQLite verification. Citations are checked against retrieved
  ticket IDs.
- **AI Analytics Studio:** request a structured report with safe chart
  selections, verified aggregates, Markdown download, and deterministic
  degraded-mode output.
- **Ticket AI:** summarize a ticket, draft resolution notes, suggest category
  and priority, and find similar historical tickets. Suggestions are editable
  and are not saved automatically.
- **Conversational ReAct agent:** bounded, per-session chat with validated,
  read-only ticket, analytics, and similar-ticket tools; cited IDs and
  transparent tool calls.
- **Guardrails:** shared provider layer, PII masking, untrusted-data
  delimiters, injection warnings, bounded context/rate/timeout, citation and
  output checks, and SLA honesty checks.
- **Evaluation harness:** 50 live-data prompts, resumable JSONL runs, metrics,
  Markdown summary, charts, optional LLM judge, and human rating template.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit frontend] --> API[FastAPI routers]
    API --> TICKETS[Ticket API]
    API --> ANALYTICS[Analytics API]
    API --> TICKETAI[Ticket AI API]
    API --> AGENT[Agent APIs]
    TICKETS --> SERVICES[Copilot services and tools]
    ANALYTICS --> SERVICES
    TICKETAI --> SERVICES
    AGENT --> SERVICES
    SERVICES --> SQLITE[(SQLite / SQLAlchemy)]
    SERVICES --> CHROMA[(Chroma vector store)]
    SERVICES --> GUARDS[Guardrails and prompts]
    GUARDS --> LLM[Provider-agnostic LLM layer]
    LLM --> CLOUD[OpenAI-compatible / Anthropic]
    LLM --> LOCAL[Ollama / local endpoint]
```

## Project structure

```text
frontend/                 Streamlit dashboard, analytics page, chat drawer
src/api/                  FastAPI ticket, analytics, Ticket AI, and agent routers
src/copilot/              Providers, prompts, validation, tools, RAG, guardrails
src/database/             SQLAlchemy engine/session setup
src/models/               Ticket model
src/vector_store/         Chroma collection and ticket indexing
src/ingestion/            Seed data and vector-index synchronization
eval/                     Ground truth, runner, metrics, ratings, configuration
tests/                    Pytest unit and integration tests
docs/                     Module guide, prompts, examples, limitations, checklist
```

## Requirements and installation

Use Python **3.11 or newer** (the project is tested with Python 3.14). From the
repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

`.env` is ignored by Git. Add a provider key only to your local `.env` or
environment; never commit credentials.

## Configuration

All settings and provider examples are documented in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md). Example provider configurations
are also included as commented alternatives in `.env.example`:

- OpenAI: `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, optional `LLM_MODEL`.
- Anthropic: `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`.
- OpenRouter or Groq: OpenAI-compatible provider with the corresponding
  `LLM_BASE_URL`, `LLM_MODEL`, and provider key.
- Ollama: `LLM_PROVIDER=ollama`, `LLM_MODEL`, and optional
  `OLLAMA_BASE_URL` (defaults to `http://localhost:11434`).

## Load and index ticket data

The seed command adds the repository's synthetic sample tickets and indexes
them; it is designed to be idempotent:

```bash
python -m src.ingestion.seed_tickets
```

To repair or rebuild the vector index from SQLite:

```bash
python -m src.ingestion.sync_index
```

The seed corpus is generated example data. For production use, load approved
and appropriately protected ticket data through your data-ingestion process.

## Run the application

Start the API in one terminal:

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

Open API documentation at <http://localhost:8000/docs>. Start Streamlit in a
second terminal:

```bash
streamlit run frontend/app.py
```

Open the UI at <http://localhost:8501>. The UI expects the API at
`http://localhost:8000`.

Equivalent Make targets are available: `make install`, `make seed`,
`make run-api`, `make run-ui`, `make test`, and `make eval`. See the [Makefile](Makefile).

## Degraded mode without an LLM

The application does not require an LLM to start. Set `LLM_PROVIDER=none` or
leave provider keys unset. Ticket creation/search, the dashboard, structured
database queries, deterministic analytics reports, and similar-ticket retrieval
remain usable. Generated explanations and Ticket AI prose are unavailable and
the app labels the deterministic fallback or returns retrieved tickets only.

Verify no-LLM behavior with:

```bash
LLM_PROVIDER=none .venv/bin/pytest -q tests/test_agent.py tests/test_degraded_mode.py
```

The full suite also includes provider-free fallback tests.

## Tests and evaluation

Run all tests:

```bash
.venv/bin/pytest -q tests
```

Refresh the 50 evaluation prompts from the current database, then run a
five-prompt offline smoke test:

```bash
.venv/bin/python -m eval.ground_truth
.venv/bin/python -m eval.run_eval \
  --models openai:mock-cloud ollama:mock-local \
  --variants zero_shot few_shot cot_style \
  --limit 5 --out eval/results/smoke.jsonl --mock-llm
```

Run the full live comparison (requires the configured cloud key and a running
Ollama daemon/model):

```bash
.venv/bin/python -m eval.ground_truth
.venv/bin/python -m eval.run_eval \
  --models openai:gpt-4o-mini ollama:llama3.1 \
  --variants zero_shot few_shot cot_style \
  --out eval/results/full.jsonl
```

Evaluation runs append to JSONL and skip already completed prompt/model/variant
keys, so interrupted runs can be resumed. Results and generated charts are
written under `eval/results/`. See [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
for the module guide, prompt text, example I/O, limitations, and synopsis
checklist.
