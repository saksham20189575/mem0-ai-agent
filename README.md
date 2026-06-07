# MemoryMate

Stateful personal assistant with long-term memory, built for the mem0 masterclass.

## Prerequisites

- Python 3.10+
- [Groq API key](https://console.groq.com)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

cp .env.example .env
# Edit .env and set GROQ_API_KEY
```

## Validate environment (Phase 0)

```bash
./scripts/run_phase0.sh
```

## Run

```bash
# Web UI + API
uvicorn memorymate.api:app --reload --port 8000
# Open http://localhost:8000

# CLI REPL
memorymate --user-id priya
```

## Docs

- [Problem statement](docs/problemStatement.md)
- [Architecture](docs/architecture.md)
- [Implementation plan](docs/implementation-plan.md)
- [Edge cases](docs/edge-cases.md)
