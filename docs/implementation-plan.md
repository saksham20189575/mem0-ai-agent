# MemoryMate — Phase-Wise Implementation Plan

> Step-by-step build guide for the masterclass agent described in [problemStatement.md](./problemStatement.md) and [architecture.md](./architecture.md).

This plan turns the 1-hour live session into concrete phases. Each phase has a **goal**, **tasks**, **files to touch**, **verification steps**, and a **demo checkpoint** so you know when to move on.

---

## Table of Contents

1. [Overview](#overview)
2. [Timeline at a Glance](#timeline-at-a-glance)
3. [Phase 0 — Pre-Class Setup](#phase-0--pre-class-setup)
4. [Phase 1 — Project Scaffold](#phase-1--project-scaffold)
5. [Phase 2 — Memory Layer (mem0)](#phase-2--memory-layer-mem0)
6. [Phase 3 — Groq LLM Client](#phase-3--groq-llm-client)
7. [Phase 4 — Core Agent Loop](#phase-4--core-agent-loop)
8. [Phase 5 — Web UI + API](#phase-5--web-ui--api)
9. [Phase 6 — Layer 1: Persistent Identity](#phase-6--layer-1-persistent-identity)
10. [Phase 7 — Layer 2: Self-Updating Memory](#phase-7--layer-2-self-updating-memory)
11. [Phase 8 — Layer 3: Semantic Recall](#phase-8--layer-3-semantic-recall)
12. [Phase 9 — Layer 4: Tool Use + Memory](#phase-9--layer-4-tool-use--memory)
13. [Phase 10 — Demo Polish & Live Run](#phase-10--demo-polish--live-run)
14. [Phase 11 — Stretch Goals](#phase-11--stretch-goals)
15. [Risk Register & Troubleshooting](#risk-register--troubleshooting)
16. [Final Deliverables Checklist](#final-deliverables-checklist)

---

## Overview

### What we're building

**MemoryMate** — a browser-based personal assistant that:

- Remembers users across server restarts (mem0 + Qdrant on disk)
- Reconciles contradictory facts (UPDATE/DELETE via mem0)
- Retrieves memories by meaning, not keywords
- Uses Groq for all LLM inference (chat, extraction, reconciliation)
- Uses local HuggingFace embeddings (no second API key)
- Calls tools personalized by stored memories

### Build philosophy

| Principle | Implementation |
| --- | --- |
| Thin agent, thick memory layer | ~40 lines for the core loop; mem0 owns extract/reconcile/retrieve |
| Layer by layer | Each phase adds one capability; prior phases keep working |
| Demo-driven | Every phase ends with something you can show in the browser |
| Fail fast on setup | Phase 0 validates API keys and mem0 before writing agent code |

### Phase dependency graph

```text
Phase 0 (Setup)
    │
    ▼
Phase 1 (Scaffold) ──▶ Phase 2 (mem0) ──▶ Phase 3 (Groq)
                              │                  │
                              └────────┬─────────┘
                                       ▼
                               Phase 4 (Agent Loop)
                                       │
                                       ▼
                               Phase 5 (Web UI + API)
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                  ▼
              Phase 6 (L1)       Phase 7 (L2)       Phase 8 (L3)
                    │                  │                  │
                    └──────────────────┼──────────────────┘
                                       ▼
                               Phase 9 (L4 Tools)
                                       │
                                       ▼
                              Phase 10 (Demo Polish)
                                       │
                                       ▼
                              Phase 11 (Stretch)
```

---

## Timeline at a Glance

Maps phases to the [1-hour masterclass roadmap](./problemStatement.md#the-1-hour-build-roadmap).

| Masterclass slot | Phases | Focus |
| --- | --- | --- |
| Before class | Phase 0 | API keys, deps, smoke test |
| 0:00–0:10 | — | Problem + architecture walkthrough (no coding) |
| 0:10–0:25 | Phases 1–5 | Scaffold → mem0 → Groq → agent loop → web UI |
| 0:25–0:40 | Phases 6–8 | Persistence, reconciliation, semantic recall |
| 0:40–0:52 | Phase 9 | Calculator + scheduler tools |
| 0:52–1:00 | Phase 10 | Full Priya demo, Q&A |
| After class | Phase 11 | Graph memory, multi-agent, scoped memory |

| Phase | Name | Est. time (live) | Cumulative |
| --- | --- | --- | --- |
| 0 | Pre-class setup | 15 min (pre-work) | — |
| 1 | Project scaffold | 5 min | 5 min |
| 2 | Memory layer (mem0) | 8 min | 13 min |
| 3 | Groq LLM client | 5 min | 18 min |
| 4 | Core agent loop | 7 min | 25 min |
| 5 | Web UI + API | 10 min | 35 min |
| 6 | Layer 1 — Persistent identity | 5 min | 40 min |
| 7 | Layer 2 — Self-updating memory | 5 min | 45 min |
| 8 | Layer 3 — Semantic recall | 5 min | 50 min |
| 9 | Layer 4 — Tool use + memory | 12 min | 62 min |
| 10 | Demo polish & live run | 8 min | 70 min |
| 11 | Stretch goals | open-ended | — |

---

## Phase 0 — Pre-Class Setup

**Goal:** Validate environment and API keys so Phases 1–5 run without surprises during the live session.

**Masterclass slot:** Complete before arriving (~15 minutes).

### Tasks

- [ ] Install Python 3.10+ (`python3 --version`)
- [ ] Create a Groq API key at [console.groq.com](https://console.groq.com)
- [ ] Clone or create the `masterclass` repo
- [ ] Create `.env` from `.env.example`:

```bash
GROQ_API_KEY=gsk_...
MEMORYMATE_USER_ID=priya
MEMORYMATE_PORT=8000
```

- [ ] Install dependencies and run mem0 smoke test:

```bash
pip install mem0ai groq python-dotenv sentence-transformers
```

```python
# scripts/smoke_test_mem0.py
import os
from dotenv import load_dotenv
from mem0 import Memory

load_dotenv()

config = {
    "vector_store": {
        "provider": "qdrant",
        "config": {"path": "./data/qdrant", "embedding_model_dims": 384},
    },
    "llm": {
        "provider": "groq",
        "config": {"model": "llama-3.3-70b-versatile", "temperature": 0.1},
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "multi-qa-MiniLM-L6-cos-v1",
            "embedding_dims": 384,
        },
    },
}
m = Memory.from_config(config)
m.add(
    [{"role": "user", "content": "My name is Test User."}],
    user_id="smoke_test",
)
results = m.search("What is my name?", filters={"user_id": "smoke_test"})
assert results["results"], "Smoke test failed: no memories returned"
print("✓ mem0 + Groq LLM + HuggingFace embeddings working")
```

- [ ] Run Groq chat smoke test:

```python
from groq import Groq
client = Groq()
r = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Say hello in one word."}],
)
print(r.choices[0].message.content)
```

### Verification

| Check | Expected |
| --- | --- |
| `smoke_test_mem0.py` | Prints success; `./data/qdrant` directory created |
| Groq smoke test | Returns a one-word greeting |
| `.env` not committed | Listed in `.gitignore` |

### Demo checkpoint

None — this phase is invisible to the audience but prevents 10 minutes of live debugging.

---

## Phase 1 — Project Scaffold

**Goal:** Create the directory structure and dependency manifest from [architecture.md](./architecture.md#proposed-project-structure).

**Masterclass slot:** 0:10–0:15 (first 5 minutes of coding).

### Tasks

- [ ] Create `pyproject.toml` (or `requirements.txt`) with:

```text
mem0ai
groq
fastapi
uvicorn[standard]
python-dotenv
pydantic
sentence-transformers
```

- [ ] Create package layout:

```text
src/memorymate/
  __init__.py
  agent.py          # stub
  memory.py         # stub
  llm.py            # stub
  prompts.py        # stub
  api.py            # stub
static/
  index.html        # placeholder
  style.css
  app.js
config/
  mem0_config.yaml
scripts/
  smoke_test_mem0.py
.env.example
.gitignore          # .env, data/, __pycache__, .venv
```

- [ ] Add `config/mem0_config.yaml` (Groq LLM + HuggingFace embedder + local Qdrant path)
- [ ] Add empty `README.md` with run instructions placeholder

### Files to create

| File | Purpose |
| --- | --- |
| `pyproject.toml` | Dependencies and package metadata |
| `config/mem0_config.yaml` | mem0 Groq configuration |
| `.env.example` | Documented env var template |
| `src/memorymate/__init__.py` | Package marker |

### Verification

```bash
pip install -e .
python -c "import memorymate; print('ok')"
```

### Demo checkpoint

Project structure exists; imports work. No user-facing demo yet.

---

## Phase 2 — Memory Layer (mem0)

**Goal:** Wrap mem0 in a thin `memory.py` module with `search`, `add`, and `format_for_prompt`.

**Masterclass slot:** 0:15–0:20.

**Teaches:** The memory layer is a separate concern from the agent; you only need `search()` and `add()`.

### Tasks

- [ ] Implement `MemoryClient` class in `src/memorymate/memory.py`:

```python
class MemoryClient:
    def __init__(self, config_path: str = "config/mem0_config.yaml"): ...

    def search(self, query: str, user_id: str, top_k: int = 3) -> list[dict]: ...

    def add(self, messages: list[dict], user_id: str) -> None: ...

    def get_all(self, user_id: str) -> list[dict]: ...

    @staticmethod
    def format_for_prompt(memories: list[dict]) -> str: ...
```

- [ ] Load config from YAML via `Memory.from_config()` or `Memory.from_config_file()`
- [ ] Use persistent Qdrant path `./data/qdrant` (not `/tmp/qdrant`)
- [ ] Always pass `filters={"user_id": user_id}` on `search()`
- [ ] `format_for_prompt()` returns bullet list:

```text
- Name is Priya
- User is vegetarian
- Saving for a trip to Japan
```

- [ ] Add basic logging for search results (count + top score)

### Files to create/modify

| File | Changes |
| --- | --- |
| `src/memorymate/memory.py` | Full implementation |
| `config/mem0_config.yaml` | Groq LLM + HuggingFace embedder config |

### Verification

```python
from memorymate.memory import MemoryClient

mem = MemoryClient()
mem.add(
    [
        {"role": "user", "content": "I'm Priya, vegetarian, saving for Japan."},
        {"role": "assistant", "content": "Got it!"},
    ],
    user_id="priya",
)
results = mem.search("diet preferences", user_id="priya")
print(mem.format_for_prompt(results))
all_mems = mem.get_all(user_id="priya")
print(f"Stored {len(all_mems)} memories")
```

### Demo checkpoint

Run from terminal; show extracted facts printed as bullets. Narrate: *"mem0 extracted facts — we didn't write extraction logic."*

---

## Phase 3 — Groq LLM Client

**Goal:** Implement a Groq wrapper that supports chat completions and (later) tool calling.

**Masterclass slot:** 0:20–0:22.

**Teaches:** Groq provides fast chat completions; the agent loop stays a thin orchestration layer.

### Tasks

- [ ] Implement `GroqLLMClient` in `src/memorymate/llm.py`:

```python
@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict] | None = None

class GroqLLMClient:
    def __init__(self, model: str = "llama-3.3-70b-versatile"): ...

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> LLMResponse: ...
```

- [ ] Read `GROQ_API_KEY` from environment (via `python-dotenv`)
- [ ] Default `temperature=0.7` for chat; mem0 config uses `0.1` for extraction
- [ ] Parse `tool_calls` from Groq response when `tools` is provided

- [ ] Implement `src/memorymate/prompts.py`:

```python
SYSTEM_PROMPT_TEMPLATE = """You are MemoryMate, a helpful personal assistant.
Use the user's memories to personalize your responses.

## What you know about this user
{memories}

## Instructions
- Be warm and concise
- Acknowledge when the user updates a fact about themselves
- Use tools when calculation or scheduling is needed
"""

def build_system_prompt(memories_text: str) -> str: ...
```

### Files to create/modify

| File | Changes |
| --- | --- |
| `src/memorymate/llm.py` | Groq client |
| `src/memorymate/prompts.py` | System prompt template |

### Verification

```python
from memorymate.llm import GroqLLMClient
from memorymate.prompts import build_system_prompt

llm = GroqLLMClient()
messages = [
    {"role": "system", "content": build_system_prompt("- Name is Priya")},
    {"role": "user", "content": "What's my name?"},
]
r = llm.chat(messages)
print(r.text)  # Should mention Priya
```

### Demo checkpoint

Terminal chat with hardcoded memory in system prompt. Shows Groq responding with injected context.

---

## Phase 4 — Core Agent Loop

**Goal:** Wire `search → prompt → Groq → add` into `MemoryMateAgent`. This is the ~40-line heart of the project.

**Masterclass slot:** 0:22–0:25.

**Teaches:** The read-augment-write pattern that makes a stateless LLM stateful.

### Tasks

- [ ] Implement `MemoryMateAgent` in `src/memorymate/agent.py`:

```python
@dataclass
class ChatResult:
    text: str
    memories_used: list[dict]

class MemoryMateAgent:
    def __init__(
        self,
        memory: MemoryClient,
        llm: GroqLLMClient,
        tools: list | None = None,
    ): ...

    def chat(self, user_message: str, user_id: str) -> ChatResult:
        # 1. search
        # 2. build system prompt
        # 3. call Groq
        # 4. (tool loop — Phase 9)
        # 5. add turn to mem0
        # 6. return ChatResult
```

- [ ] Implement optional `cli.py` REPL for headless testing:

```bash
python -m memorymate.cli --user-id priya
```

- [ ] Log each step: `[agent] search → N memories`, `[agent] groq → response`, `[agent] add → stored`

### Agent loop pseudocode

```text
memories = memory.search(user_message, user_id)
system = build_system_prompt(memory.format_for_prompt(memories))
response = llm.chat([
    {"role": "system", "content": system},
    {"role": "user", "content": user_message},
])
memory.add([
    {"role": "user", "content": user_message},
    {"role": "assistant", "content": response.text},
], user_id)
return ChatResult(text=response.text, memories_used=memories)
```

### Files to create/modify

| File | Changes |
| --- | --- |
| `src/memorymate/agent.py` | Core loop |
| `src/memorymate/cli.py` | Optional REPL |

### Verification

```bash
python -m memorymate.cli --user-id priya
# Turn 1: "Hi, I'm Priya. I'm vegetarian and saving for Japan."
# Turn 2: "What do you know about me?"
# Should recall name, diet, and goal
```

### Demo checkpoint

CLI conversation works end-to-end. This is the minimum viable agent — no web UI yet.

---

## Phase 5 — Web UI + API

**Goal:** Expose the agent via FastAPI and a basic browser chat interface.

**Masterclass slot:** 0:25–0:30 (can overlap with Layer demos once minimal UI works).

**Teaches:** UI is a thin HTTP client; all intelligence stays in the agent + mem0.

### Tasks

#### Backend (`api.py`)

- [ ] Create FastAPI app with lifespan handler that initializes shared `MemoryMateAgent`
- [ ] Implement endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Health check |
| `POST` | `/api/chat` | `{message, user_id}` → `{response, memories_used}` |
| `GET` | `/api/memories` | `?user_id=priya` → list all stored facts |
| `GET` | `/` | Serve `static/index.html` |

- [ ] Mount static files (`StaticFiles` for `static/`)
- [ ] Enable CORS for `localhost`
- [ ] Pydantic models: `ChatRequest`, `ChatResponse`, `MemoryItem`

#### Frontend (`static/`)

- [ ] `index.html` — header with `user_id` input, chat thread, input + send button
- [ ] `style.css` — user messages right-aligned, assistant left-aligned, loading spinner
- [ ] `app.js`:
  - Persist `user_id` in `localStorage`
  - `POST /api/chat` on send
  - Render message bubbles
  - Show `memories_used` in a collapsible sidebar panel
  - Display errors inline

### Files to create/modify

| File | Changes |
| --- | --- |
| `src/memorymate/api.py` | FastAPI app + routes |
| `static/index.html` | Chat layout |
| `static/style.css` | Basic styling |
| `static/app.js` | Fetch + render logic |

### Verification

```bash
uvicorn memorymate.api:app --reload --port 8000
# Open http://localhost:8000
# Send: "Hi, I'm Priya. I'm vegetarian and saving for Japan."
# Sidebar should show retrieved memories (empty on first turn, populated on second)
```

### Demo checkpoint

Browser chat works. Audience can type instead of watching terminal output.

---

## Phase 6 — Layer 1: Persistent Identity

**Goal:** Prove memories survive server restart and browser close.

**Masterclass slot:** 0:30–0:35.

**Capability layer:** [Layer 1 from problem statement](./problemStatement.md#what-were-building-memorymate--a-personal-assistant-agent).

### Tasks

- [ ] Confirm Qdrant persists to `./data/qdrant` (not temp path)
- [ ] Add `user_id` field to UI; default to `priya` from env
- [ ] Add `GET /api/memories` sidebar toggle — "View all memories"
- [ ] Create `scripts/demo_session1.py` — scripted first-meeting conversation
- [ ] Document restart procedure in README

### Demo script (live)

```text
SESSION 1
─────────
1. Open http://localhost:8000 (user_id = priya)
2. "Hi, I'm Priya. I'm vegetarian and saving for a trip to Japan."
3. Open Memories sidebar → show 2–3 extracted facts
4. Stop server (Ctrl+C). Close browser.

SESSION 2
─────────
5. Restart: uvicorn memorymate.api:app --reload
6. Open browser (same user_id = priya)
7. "What do you know about me?"
8. Agent recalls name, diet, and Japan goal — nothing was in RAM
```

### Verification

| Check | Expected |
| --- | --- |
| After restart | `GET /api/memories?user_id=priya` returns stored facts |
| Agent response | Mentions Priya, vegetarian, Japan without re-introducing |
| Qdrant dir | `./data/qdrant` has data after Session 1 |

### Narration hook

```text
[mem0] EXTRACT → ADD: name=Priya, diet=vegetarian, goal=Japan trip
[process restarted — vector store on disk, not in RAM]
[mem0] RETRIEVE → 3 memories for "What do you know about me?"
```

### Demo checkpoint

The "close tab, still knows you" moment. This is the first magic trick.

---

## Phase 7 — Layer 2: Self-Updating Memory

**Goal:** Demonstrate reconciliation — contradictory facts UPDATE instead of duplicating.

**Masterclass slot:** 0:35–0:40.

**Agent code changes:** None. Behavior comes entirely from mem0 `add()`.

### Tasks

- [ ] Ensure `add()` is called after every turn (already in Phase 4)
- [ ] Add memory diff view to sidebar: show `updated_at` timestamps from `GET /api/memories`
- [ ] Create `scripts/demo_session2.py` — contradiction scenario
- [ ] Optional: log reconciliation events from `add()` return payload

### Demo script (live)

```text
PREREQUISITE: Session 1 complete (Priya, vegetarian, Japan trip)

1. "Actually I started eating chicken. Suggest a dinner for tonight."
2. Agent suggests chicken dish, references Japan trip
3. Open Memories sidebar:
   - diet fact should show "eats chicken" (not both vegetarian AND chicken)
   - Japan trip fact unchanged
4. Narrate: mem0 RECONCILE → UPDATE diet=vegetarian to diet=eats chicken
```

### Verification

| Check | Expected |
| --- | --- |
| Memory count | No duplicate diet memories |
| `get_all(user_id="priya")` | Single diet-related fact, updated timestamp |
| Agent response | Acknowledges update; doesn't say "as a vegetarian..." |

### Before vs after

```text
Before:  [diet=vegetarian]  [goal=Japan trip]
User:    "I started eating chicken"
After:   [diet=eats chicken]  [goal=Japan trip]
```

### Demo checkpoint

The "it fixed the contradiction" moment. Contrast with naive RAG that would return both chunks.

---

## Phase 8 — Layer 3: Semantic Recall

**Goal:** Indirect questions retrieve the right memory by meaning, not keyword match.

**Masterclass slot:** 0:40–0:45.

**Agent code changes:** None. `search()` query is the user's natural language message.

### Tasks

- [ ] Display memory `score` in sidebar for each retrieved memory
- [ ] Tune `top_k=3` in `memory.search()` if results are noisy
- [ ] Prepare demo prompts that avoid explicit keywords:

| User says | Should retrieve | Should NOT need |
| --- | --- | --- |
| "What should I pack for my vacation?" | Japan trip goal | word "Japan" |
| "Any dinner ideas that fit my travel plans?" | Japan trip goal | word "trip" |
| "How much should I budget for flights?" | Japan trip (if amount stored) | explicit "Japan" |

### Demo script (live)

```text
1. (With Priya profile loaded) "What should I pack for my vacation?"
2. Show sidebar: Japan trip memory retrieved (score ~0.7+)
3. Agent suggests packing list themed around Japan
4. Narrate: semantic search found "vacation" → "Japan trip" without keyword match
```

### Verification

| Check | Expected |
| --- | --- |
| Retrieved memory | Japan-related, high score |
| No keyword in query | Demo prompt doesn't contain "Japan" |
| Contrast demo | Explain naive transcript RAG would return noisy chat chunks |

### Demo checkpoint

The "it understood what I meant" moment.

---

## Phase 9 — Layer 4: Tool Use + Memory

**Goal:** Memories in the system prompt shape which tools Groq calls and with what arguments.

**Masterclass slot:** 0:45–0:52.

### Tasks

#### Tool implementations

- [ ] `src/memorymate/tools/calculator.py`:

```python
def calculate(expression: str) -> str:
    """Safely evaluate math expression (use ast or numexpr, not eval)."""
```

- [ ] `src/memorymate/tools/scheduler.py`:

```python
def schedule_reminder(datetime: str, message: str) -> str:
    """Log reminder to file or in-memory store; return confirmation."""
```

- [ ] `src/memorymate/tools/__init__.py` — export `TOOLS` schema + `TOOL_HANDLERS` dict

#### Agent tool loop

- [ ] Extend `MemoryMateAgent.chat()`:

```text
response = llm.chat(messages, tools=TOOLS)
while response.tool_calls:
    for call in response.tool_calls:
        result = TOOL_HANDLERS[call.name](**call.arguments)
        append tool result to messages
    response = llm.chat(messages, tools=TOOLS)
```

- [ ] Pass `tools=TOOLS` to Groq only when tools are enabled
- [ ] Update system prompt: "Use tools when calculation or scheduling is needed"

#### Tool schemas (Groq function calling)

- [ ] `calculate` — math expressions
- [ ] `schedule_reminder` — ISO datetime + message
- [ ] Optional: `get_current_time` — helps scheduler compute relative dates

### Files to create/modify

| File | Changes |
| --- | --- |
| `src/memorymate/tools/calculator.py` | Calculator tool |
| `src/memorymate/tools/scheduler.py` | Scheduler tool |
| `src/memorymate/tools/__init__.py` | Schemas + handlers |
| `src/memorymate/agent.py` | Tool execution loop |

### Demo scripts (live)

**Demo A — Calculator + memory:**

```text
User: "I'm saving ₹5L for my Japan trip. What's 15% of that?"
→ search retrieves savings goal
→ Groq calls calculate("500000 * 0.15")
→ "₹75,000 — about 15% of your Japan savings goal"
```

**Demo B — Scheduler + memory:**

```text
User: "Remind me 2 weeks before my Japan trip to book flights."
→ search retrieves Japan trip
→ Groq calls schedule_reminder(datetime="...", message="Book flights for Japan")
→ "Done — reminder set for Nov 15"
```

### Verification

| Check | Expected |
| --- | --- |
| Tool called | Visible in server logs |
| Args informed by memory | Reminder message references Japan |
| Final response | Natural language confirmation |
| `add()` after turn | May store new preference about reminders |

### Demo checkpoint

The "personalized action, not just personalized chat" moment.

---

## Phase 10 — Demo Polish & Live Run

**Goal:** Run the full Priya demo end-to-end with narration hooks; handle edge cases.

**Masterclass slot:** 0:52–1:00.

### Tasks

- [ ] Add loading indicator in UI during `POST /api/chat`
- [ ] Add `[mem0]` narration lines to server logs (or UI debug panel)
- [ ] Handle error states:
  - Missing `GROQ_API_KEY` → clear error message
  - Groq rate limit → retry or friendly message
  - Empty `user_id` → validation error
- [ ] Write `README.md` with setup + run instructions
- [ ] Rehearse full demo script (both sessions + tools)

### Full live demo script

```text
─────────────  SESSION 1  ─────────────
Browser: user_id = priya
You:     "Hi, I'm Priya. I'm vegetarian and saving for a trip to Japan."
         → show sidebar memories after response
         → [mem0] EXTRACT → ADD × 3
Stop server. Close browser.

─────────────  SESSION 2  ─────────────
Restart server. Reopen browser.
You:     "Actually I started eating chicken. Suggest a dinner for tonight."
         → [mem0] RECONCILE → UPDATE diet
         → [mem0] RETRIEVE → Japan trip
         → chicken teriyaki suggestion

You:     "What should I pack for my vacation?"
         → semantic recall (no "Japan" keyword)

You:     "Remind me 2 weeks before my trip to book flights."
         → schedule_reminder tool call
```

### Verification

| Check | Expected |
| --- | --- |
| End-to-end latency | < 3 seconds per turn |
| Sidebar | Shows memories + scores |
| Full demo | Runs without code changes mid-demo |
| Q&A ready | Can explain search vs add vs reconcile |

### Before mem0 vs after mem0 (talking points)

| Capability | Stateless chatbot | MemoryMate |
| --- | --- | --- |
| Survives restart | No | Yes |
| Cost as history grows | Linear | Flat (top-k) |
| Contradictions | Keeps both | Reconciles |
| Retrieval | Keywords / full history | Semantic |

---

## Phase 11 — Stretch Goals

**Goal:** Extend MemoryMate for participants who want to go further after the session.

**Masterclass slot:** Q&A and post-class.

### 11a — Graph memory (Layer 5)

- [ ] Enable mem0 entity/graph features
- [ ] Store relational facts: "Priya is traveling with Alex"
- [ ] Demo: "Who am I traveling with?" → retrieves relationship, not just flat fact

### 11b — Multi-agent shared memory

- [ ] Add `agent_id` parameter to `add()` and `search()`
- [ ] Run two agents (planner + chat) sharing one `user_id`
- [ ] Use OR filters for cross-agent recall

### 11c — Scoped memory (user + session)

- [ ] Pass `run_id=session_id` for ephemeral task context
- [ ] Search both user-level and session-level memories
- [ ] `delete_all(run_id=session_id)` on session end

### 11d — Self-hosted vector store

- [ ] Swap Qdrant local path for Postgres + pgvector or hosted Qdrant
- [ ] Update `config/mem0_config.yaml`

### 11e — Streaming responses

- [ ] Groq streaming in `llm.py`
- [ ] Server-Sent Events from `/api/chat/stream`
- [ ] Token-by-token render in `app.js`

### 11f — mem0 Platform (managed)

- [ ] Swap `Memory` for `MemoryClient(api_key=...)`
- [ ] Use mem0 dashboard to inspect memories visually

---

## Risk Register & Troubleshooting

| Risk | Symptom | Fix |
| --- | --- | --- |
| Groq model deprecated | 400 `model_decommissioned` | Use `llama-3.3-70b-versatile` explicitly in config |
| Embedding dim mismatch | Qdrant dimension error on `add()` | Set `embedding_model_dims: 384` in Qdrant config to match HuggingFace model |
| HuggingFace model download fails | Timeout on first `add()` | Pre-run smoke test; ensure network access for initial model download |
| Qdrant path in `/tmp` | Memories lost on reboot | Use `./data/qdrant` |
| Async `add()` delay | Next turn missing just-stored fact | Wait 1–2s or poll; mention in demo narration |
| Groq rate limit | 429 during live demo | Pre-warm with smoke test; have CLI fallback |
| CORS error | UI can't reach API | Add `CORSMiddleware` for localhost |
| Empty search results | Agent seems amnesiac | Check `user_id` matches; verify Qdrant has data |
| Tool not called | LLM answers without tool | Strengthen system prompt; use more explicit user phrasing in demo |

### Quick diagnostics

```bash
# Check stored memories
curl "http://localhost:8000/api/memories?user_id=priya"

# Health check
curl http://localhost:8000/api/health

# Inspect Qdrant data dir
ls -la ./data/qdrant
```

---

## Final Deliverables Checklist

### Code

- [ ] `src/memorymate/agent.py` — core loop with optional tool execution
- [ ] `src/memorymate/memory.py` — mem0 wrapper
- [ ] `src/memorymate/llm.py` — Groq client
- [ ] `src/memorymate/api.py` — FastAPI + static files
- [ ] `src/memorymate/tools/` — calculator + scheduler
- [ ] `static/` — working chat UI with memories sidebar
- [ ] `config/mem0_config.yaml` — Groq LLM + HuggingFace embedder

### Docs

- [ ] `README.md` — setup, env vars, run, demo script
- [ ] `.env.example` — all required keys documented

### Demos

- [ ] Session 1 → Session 2 persistence demo
- [ ] Contradiction / reconciliation demo
- [ ] Semantic recall demo (no keyword)
- [ ] Tool + memory demo (scheduler or calculator)

### Tests (recommended)

- [ ] `tests/test_agent_loop.py` — mock mem0 + Groq
- [ ] `tests/test_api.py` — `/api/chat` and `/api/health`
- [ ] `scripts/smoke_test_mem0.py` — pre-class validation

---

## References

- [Problem Statement](./problemStatement.md) — motivation, layers, live demo script
- [Architecture](./architecture.md) — components, data flows, configuration
- [mem0 Python Quickstart](https://docs.mem0.ai/open-source/python-quickstart)
- [mem0 Groq Configuration](https://docs.mem0.ai/components/llms/models/groq)
- [Groq Console](https://console.groq.com)
