# DocDacity Intelligent Document Assistant

An interactive CLI assistant for financial and healthcare-style documents. It classifies what you want (Q&A, summarization, or calculation), runs specialized LangGraph agents with tools, and keeps session memory across turns.

## Features

- **Intent routing** — Sends each message to a Q&A, summarization, or calculation agent.
- **Tool-backed answers** — Search, read, and summarize documents; run math through a safe calculator tool.
- **Structured outputs** — Pydantic schemas for answers, summaries, calculations, and intent labels.
- **Session persistence** — Conversations saved under `./sessions`; tool usage logged under `./logs`.
- **Simulated corpus** — Sample invoices, contracts, and claims loaded in memory (no vector DB required).

## Architecture

```mermaid
flowchart LR
  User[CLI main.py] --> Assistant[DocumentAssistant]
  Assistant --> Graph[LangGraph workflow]
  Graph --> Classify[classify_intent]
  Classify --> QA[qa_agent]
  Classify --> Sum[summarization_agent]
  Classify --> Calc[calculation_agent]
  QA --> Memory[update_memory]
  Sum --> Memory
  Calc --> Memory
  Memory --> End[END]
  QA --> Tools[Tools]
  Sum --> Tools
  Calc --> Tools
  Tools --> Retriever[SimulatedRetriever]
```

**Workflow (per message)**

1. `classify_intent` — LLM structured output → `UserIntent` → route to the right agent (with guards so filter/search queries stay on Q&A).
2. Specialist agent — ReAct-style agent with tools and a task-specific response schema.
3. `update_memory` — Refreshes conversation summary and active document IDs.

## Requirements

- Python **3.14** (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) recommended for installs, or any venv + `pip`
- [OpenRouter](https://openrouter.ai/) API key

## Setup

1. **Clone or open the project** and create a virtual environment:

   ```bash
   cd doc_assistant_project
   uv sync
   ```

   Or with plain venv:

   ```bash
   python3.14 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

2. **Environment variables** — Create a `.env` file in the project root:

   ```env
   OPENROUTER_API_KEY=your_openrouter_key_here
   MODEL_NAME=z-ai/glm-5.3:free
   SESSION_STORAGE_PATH=./sessions
   ```

   Get a key from [OpenRouter](https://openrouter.ai/keys). Use any model ID OpenRouter supports; free-tier models often work for development.

3. **IDE (optional)** — Point the Python interpreter at `.venv/bin/python`. The repo includes `.vscode/settings.json` for Cursor/VS Code.

## Run

```bash
uv run python main.py
```

Or:

```bash
source .venv/bin/activate
python main.py
```

You will be prompted for a user ID (default `demo_user`), then enter messages in a loop.

### CLI commands

| Command | Description |
|--------|-------------|
| `/help` | Show example queries and commands |
| `/docs` | List sample documents and amounts |
| `/quit` | Exit |

### Example queries

- `What's the total amount in invoice INV-001?`
- `Find documents with amounts over $50,000`
- `Summarize all contracts`
- `Calculate the sum of all invoice totals`
- `what 50 * 240 - 30` (standalone math uses only the calculator)

Successful turns may print **intent**, **tools used**, **sources**, and an updated **conversation summary**.

## Project layout

```
doc_assistant_project/
├── main.py              # Interactive CLI entrypoint
├── pyproject.toml       # Dependencies and Python version
├── .env                 # Local secrets (not committed)
├── sessions/            # Saved session JSON files
├── logs/                # Tool usage logs
└── src/
    ├── assistant.py     # DocumentAssistant, sessions, process_message
    ├── agent.py         # LangGraph nodes and workflow
    ├── tools.py         # calculator, document_search, reader, statistics
    ├── retrieval.py     # SimulatedRetriever and sample documents
    ├── schemas.py       # Pydantic models for intents and responses
    └── prompts.py       # System and intent prompts
```

## Tools

| Tool | Purpose |
|------|---------|
| `calculator` | Safe evaluation of math expressions (required for all numeric results in the calculation agent) |
| `document_search` | Keyword, type, and amount-based search |
| `document_reader` | Full text for a document ID |
| `document_statistics` | Aggregate stats over the corpus |

## Configuration

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENROUTER_API_KEY` | Yes | — | OpenRouter API key |
| `MODEL_NAME` | No | `z-ai/glm-5.3:free` in `main.py` | Model slug on OpenRouter |
| `SESSION_STORAGE_PATH` | No | `./sessions` | Directory for session files |

The LLM client uses OpenRouter’s default API base. Do not point `ChatOpenRouter` at third-party proxies unless you use that provider’s API key.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---------|----------------|------------|
| `Import "dotenv" could not be resolved` | IDE not using project venv | Select `./.venv/bin/python` and run `uv sync` |
| `This key was not found` (HTML/400) | Wrong API base or invalid key | Use OpenRouter key + default base; confirm key in dashboard |
| `'UserIntent' object has no attribute 'content'` | Outdated `agent.py` | Route with `intent.intent_type`, store full `UserIntent` in state |
| `CalculationResponse` / `result` validation | Math query misrouted to calculation agent | Pull latest prompts/routing; prefer Q&A for “find documents over $X” |
| Checkpoint deserialization warnings | Custom types in graph state | Workflow registers schemas on `JsonPlusSerializer` (see `create_workflow`) |
| Stale tool list on a turn | Old bug counting full history | `tools_used` reflects only the current agent turn |

Start a **new session** (restart the app) if a thread was checkpointed during earlier broken runs.

## Development

Format imports and style (dependencies in `pyproject.toml`):

```bash
uv run black .
uv run isort .
```

Core stack: **LangChain**, **LangGraph**, **langchain-openrouter**, **Pydantic v2**, **python-dotenv**.