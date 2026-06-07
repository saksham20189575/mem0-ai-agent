# MemoryMate — System Architecture

> A stateful personal-assistant agent with long-term memory, powered by [mem0](https://mem0.ai).

This document describes the architecture for **MemoryMate**, the agent built in the [Masterclass problem statement](./problemStatement.md). It is written for developers who need to implement, extend, or operate the system — and for anyone who wants to understand *how* a production-grade memory layer fits into an agent loop.

---

## Table of Contents

1. [Goals and Non-Goals](#goals-and-non-goals)
2. [System Context](#system-context)
3. [High-Level Architecture](#high-level-architecture)
4. [Component Design](#component-design)
5. [The Agent Loop](#the-agent-loop)
6. [Memory Layer (mem0)](#memory-layer-mem0)
7. [Layered Capabilities](#layered-capabilities)
8. [Tool Use and Memory-Conditioned Actions](#tool-use-and-memory-conditioned-actions)
9. [Data Flow Walkthroughs](#data-flow-walkthroughs)
10. [Proposed Project Structure](#proposed-project-structure)
11. [Configuration and Deployment](#configuration-and-deployment)
12. [Security, Privacy, and Multi-Tenancy](#security-privacy-and-multi-tenancy)
13. [Observability and Debugging](#observability-and-debugging)
14. [Performance and Cost Model](#performance-and-cost-model)
15. [Stretch Goals](#stretch-goals)
16. [Design Decisions and Trade-offs](#design-decisions-and-trade-offs)

---

## Goals and Non-Goals

### Goals

| Goal | How architecture supports it |
| --- | --- |
| **Persistent identity across sessions** | All durable facts scoped by `user_id`; vector store persists on disk or in cloud |
| **Self-updating memory** | mem0 extraction + reconciliation on every `add()` |
| **Semantic recall** | Hybrid retrieval (vector + keyword + entity boost) on every `search()` |
| **Memory-conditioned tool use** | Retrieved memories injected into system prompt before tool-calling LLM pass |
| **Teachable, minimal agent code** | Thin orchestration layer (~40 lines for core loop); mem0 owns memory complexity |
| **Incremental build path** | Five explicit layers, each adding one capability without rewriting prior layers |
| **Approachable demo UI** | Simple web chat so non-developers can interact without a terminal |

### Non-Goals (for the 1-hour build)

- Full production web app (auth, user accounts, billing)
- Custom extraction or reconciliation logic (delegated entirely to mem0)
- Real-time streaming with sub-100ms memory writes (async processing is acceptable)
- Production hardening (rate limiting, audit logs, HA) — patterns are documented for extension

---

## System Context

MemoryMate sits between a human user and two capabilities: **Groq** (for chat and tool calling) and the **mem0 memory layer** (for extract, store, reconcile, retrieve — also powered by Groq for LLM steps, with local HuggingFace embeddings).

```text
┌─────────────┐         ┌──────────────────────────────────────────────────────┐
│             │  HTTP   │              MemoryMate Application                   │
│    User     │────────▶│  ┌────────────┐   ┌──────────┐    ┌─────────┐       │
│  (browser)  │◀────────│  │  Web UI    │──▶│  Agent   │───▶│  Tools  │       │
│             │         │  │ (chat page)│   │   Loop   │    │(calc,   │       │
└─────────────┘         │  └─────┬──────┘   └────┬─────┘    │schedule)│       │
                        │        │               │          └─────────┘       │
                        │        ▼               │                              │
                        │  ┌────────────┐        │                              │
                        │  │  API layer │────────┘  (FastAPI — optional CLI)   │
                        │  │  /chat     │                                       │
                        │  └────────────┘                                       │
                        └──────────────────────┼──────────────────────────────┘
                                               │
                        ┌──────────────────────┼──────────────────────┐
                        │                      │                      │
                        ▼                      ▼                      ▼
                 ┌─────────────┐       ┌─────────────┐       ┌─────────────┐
                 │   mem0      │       │  Groq API   │       │  Local /    │
                 │  (memory)   │       │  (chat +    │       │  optional   │
                 │             │       │   tools)    │       │  stores     │
                 └─────────────┘       └─────────────┘       └─────────────┘
```

**Key insight:** The LLM is stateless. MemoryMate is stateful only because it **reads from and writes to mem0** on every turn. Browser refresh or server restart does not clear long-term memory — only the in-RAM conversation buffer resets.

---

## High-Level Architecture

```text
                ┌──────────────────────────────────────────────────────────┐
   user input   │                    AGENT ORCHESTRATOR                     │
  ───────────▶  │                                                          │
                │  1. search relevant memories (mem0)                       │
                │  2. build prompt = system + memories + recent turns + msg │
                │  3. call LLM (+ optional tool calls)                        │
                │  4. execute tools if requested                            │
                │  5. add new memories from the exchange (mem0)             │
                │  6. return response to user                                 │
                └────────────┬─────────────────────────────┬────────────────┘
                             │                             │
                   search() │                             │ add()
                             ▼                             ▼
                ┌──────────────────────────────────────────────────────────┐
                │                         mem0                               │
                │                                                            │
                │   EXTRACT ──▶ RECONCILE ──▶ EMBED ──▶ STORE                 │
                │       ▲                         │                            │
                │       │                         ▼                            │
                │   Groq (facts)           Vector Store                        │
                │                              +                               │
                │                         Entity Store                           │
                │                                                            │
                │   QUERY ──▶ PREPROCESS ──▶ HYBRID SCORE ──▶ TOP-K RESULTS    │
                └──────────────────────────────────────────────────────────────┘
```

### Architectural principles

1. **Separation of concerns** — The agent orchestrates *when* to remember and *what* to say; mem0 decides *what is worth remembering* and *how to keep it consistent*.
2. **Read-augment-write** — Every turn follows the same pattern: retrieve → generate → persist. No hidden in-process state for long-term facts.
3. **Scope by identity** — `user_id` is the primary partition key for all durable memories.
4. **Prompt budget discipline** — Only top-k relevant memories enter the prompt, not full history.

---

## Component Design

### 1. Web UI (Basic Chat Interface)

**Responsibility:** Provide a browser-based chat experience for the masterclass demo and day-to-day use.

| Concern | Design choice |
| --- | --- |
| Stack | Static HTML/CSS/JS chat page served by FastAPI (or Gradio for a zero-frontend shortcut) |
| Layout | Message thread (user right, assistant left), text input + send button |
| User identity | `user_id` field in UI header (default from env); persisted in `localStorage` |
| Session display | Optional sidebar panel showing retrieved memories for the current turn (great for live demo narration) |
| Loading state | Typing indicator while agent loop runs (search → Groq → add) |
| Errors | Inline error banner when API key missing or Groq/mem0 call fails |

```text
┌─────────────────────────────────────────────────────────────┐
│  MemoryMate          User: [ priya          ]  [ Memories ] │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────────┐                            │
│  │ Got it, Priya — noted your  │  Assistant                 │
│  │ vegetarian diet and Japan   │                            │
│  │ trip goal.                  │                            │
│  └─────────────────────────────┘                            │
│                            ┌──────────────────────────────┐ │
│                            │ Suggest dinner for tonight   │ │
│                            └──────────────────────────────┘ │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  [ Type a message...                              ] [Send]  │
└─────────────────────────────────────────────────────────────┘
```

The UI holds **display state** (rendered messages for the current browser session) only. Long-term facts live in mem0, not in the frontend.

**API contract** (UI → backend):

```http
POST /api/chat
Content-Type: application/json

{
  "message": "Actually I started eating chicken. Suggest dinner.",
  "user_id": "priya"
}

→ 200 OK
{
  "response": "Thanks for the update! How about one-pan chicken teriyaki...",
  "memories_used": [
    {"memory": "Saving for a trip to Japan", "score": 0.87}
  ]
}
```

Optional endpoints for the demo sidebar:

```http
GET /api/memories?user_id=priya   → list all stored facts
GET /api/health                   → readiness check
```

### 2. API Layer (FastAPI)

**Responsibility:** HTTP boundary between the web UI and the agent orchestrator.

| Concern | Design choice |
| --- | --- |
| Framework | FastAPI — async-friendly, auto OpenAPI docs at `/docs` |
| CORS | Allow `localhost` origins for local dev |
| Static files | Serve `static/index.html` and assets from `/` |
| Agent lifecycle | Single shared `MemoryMateAgent` instance at startup |
| CLI fallback | Optional `cli.py` REPL for terminal-only debugging |

```python
# Conceptual FastAPI wiring
app = FastAPI()
agent = MemoryMateAgent(memory=..., llm=GroqClient(...), tools=...)

@app.post("/api/chat")
async def chat(req: ChatRequest) -> ChatResponse:
    result = agent.chat(req.message, user_id=req.user_id)
    return ChatResponse(response=result.text, memories_used=result.memories)
```

### 3. Agent Orchestrator

**Responsibility:** Implement the core agent loop; wire mem0 and LLM together.

```python
# Conceptual interface — the heart of MemoryMate
class MemoryMateAgent:
    def __init__(self, memory: MemoryClient, llm: LLMClient, tools: list[Tool]):
        ...

    def chat(self, user_message: str, user_id: str) -> str:
        memories = self.memory.search(user_message, filters={"user_id": user_id})
        prompt = self._build_system_prompt(memories)
        response = self.llm.generate(prompt, user_message, tools=self.tools)
        if response.tool_calls:
            response = self._execute_tools(response)
        self.memory.add(
            [{"role": "user", "content": user_message},
             {"role": "assistant", "content": response.text}],
            user_id=user_id,
        )
        return response.text
```

Subcomponents:

| Subcomponent | Role |
| --- | --- |
| **Prompt builder** | Formats retrieved memories into a system-prompt block |
| **LLM client** | Chat completions with optional function/tool calling |
| **Tool executor** | Dispatches tool calls, returns results to LLM for final answer |
| **Memory formatter** | Converts `search()` results to bullet list for prompt injection |

### 4. Memory Client (mem0)

**Responsibility:** All long-term and session-scoped memory operations.

Two deployment modes:

| Mode | SDK entry point | Best for |
| --- | --- | --- |
| **Managed (Platform)** | `from mem0 import MemoryClient` | Zero-ops, dashboard, webhooks |
| **Self-hosted (OSS)** | `from mem0 import Memory` | Local dev, full data ownership |

MemoryMate works identically at the orchestration layer; only initialization differs.

### 5. LLM Provider (Groq)

**Responsibility:** Generate assistant responses; optionally decide tool invocations. **Groq** is the primary LLM for MemoryMate — fast inference (LPU hardware) keeps the demo responsive during live masterclass sessions.

| Role in system | Model | Called by |
| --- | --- | --- |
| **Chat + tools** | `llama-3.3-70b-versatile` | Agent orchestrator (via `groq` SDK) |
| **Fact extraction** | `llama-3.3-70b-versatile` | mem0 internally on `add()` |
| **Reconciliation** | Same Groq model | mem0 internally on `add()` |
| **Embeddings** | `multi-qa-MiniLM-L6-cos-v1` (HuggingFace, local) | mem0 internally — runs on-device via `sentence-transformers` |

> **Note:** Groq powers all LLM calls (chat, extraction, reconciliation). Embeddings use a local HuggingFace model — no second API key required. Set `embedding_model_dims: 384` in the Qdrant config to match the embedder output.

**Agent-side Groq client:**

```python
from groq import Groq

class GroqLLMClient:
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.client = Groq()  # reads GROQ_API_KEY from env
        self.model = model

    def generate(self, messages: list, tools: list | None = None) -> LLMResponse:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=0.7,
        )
        return LLMResponse.from_groq(response)
```

Groq exposes a standard chat-completions API with tool/function calling support — the agent loop uses the `groq` SDK directly.

### 6. Tool Registry (Layer 4+)

**Responsibility:** Expose callable functions the LLM can invoke.

| Tool | Example use with memory |
| --- | --- |
| `calculator` | "What's 15% of my savings goal?" — memory provides the goal amount |
| `schedule_reminder` | "Remind me before my Japan trip" — memory provides trip context |
| `get_time` | Baseline utility for scheduling demos |

Tools are **stateless**; personalization comes from memories injected into the prompt before the LLM chooses which tool to call and with what arguments.

### 7. Storage Backends (via mem0)

| Store | Purpose | Default (OSS) |
| --- | --- | --- |
| **Vector store** | Semantic similarity search over memory embeddings | Qdrant (`/tmp/qdrant`) |
| **History DB** | Change log / audit of memory operations | SQLite (`~/.mem0/history.db`) |
| **Entity store** | Relationship-aware retrieval boost | Managed by mem0 |

---

## The Agent Loop

The agent loop is intentionally small. Every turn executes the same sequence:

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant W as Web UI
    participant API as FastAPI
    participant A as Agent Orchestrator
    participant M as mem0
    participant G as Groq
    participant T as Tools

    U->>W: type message + send
    W->>API: POST /api/chat
    API->>A: chat(message, user_id)
    A->>M: search(query, filters={user_id})
    M-->>A: top-k memories
    A->>A: build system prompt + memories
    A->>G: chat.completions (tools?)
    alt tool calls requested
        G-->>A: tool_calls
        A->>T: execute tools
        T-->>A: tool results
        A->>G: chat with tool results
    end
    G-->>A: assistant response
    A->>M: add([user, assistant], user_id)
    Note over M: extract → reconcile → embed → store
    A-->>API: response + memories_used
    API-->>W: JSON response
    W-->>U: render assistant bubble
```

### Prompt structure

```text
┌─────────────────────────────────────────────────────────┐
│ SYSTEM                                                   │
│  You are MemoryMate, a helpful personal assistant.       │
│  Use the user's memories to personalize responses.       │
│                                                          │
│  ## What you know about this user                        │
│  - Name is Priya                                         │
│  - User eats chicken (updated from vegetarian)           │
│  - Saving for a trip to Japan                            │
│                                                          │
│  ## Instructions                                         │
│  - Acknowledge updates when the user changes a fact      │
│  - Use tools when calculation or scheduling is needed    │
├─────────────────────────────────────────────────────────┤
│ USER: Actually I started eating chicken. Suggest dinner. │
└─────────────────────────────────────────────────────────┘
```

### In-flight vs durable memory

| Type | Lifetime | Managed by |
| --- | --- | --- |
| **Conversation buffer** | Current turn (incl. tool call chain) | Agent orchestrator (RAM) |
| **Session memory** | Minutes–hours | mem0 via `run_id` (optional) |
| **User memory** | Weeks–forever | mem0 via `user_id` |

For the masterclass demo, Layer 1–4 use **user memory only** (`user_id`). Session scoping is a stretch-goal pattern.

---

## Memory Layer (mem0)

mem0 is not a database wrapper. It runs an intelligent pipeline on every write and a hybrid retrieval pipeline on every read.

### Write path: `add()`

```text
Messages In (user + assistant turn)
        │
        ▼
┌───────────────────┐
│  1. EXTRACTION     │  LLM extracts salient facts from the exchange
│     (infer=True)   │  e.g. "diet=eats chicken", "goal=Japan trip"
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  2. RECONCILIATION │  Compare new facts vs existing memories for this user
│                    │  ADD    — genuinely new fact
│                    │  UPDATE — refined or changed fact
│                    │  DELETE — contradicted / superseded fact
│                    │  NOOP   — redundant, nothing new
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  3. STORAGE        │  Embed facts → vector store
│                    │  Extract entities → entity store
│                    │  Attach metadata (user_id, timestamp, source)
└───────────────────┘
```

**Why reconciliation matters:** Without it, "I'm vegetarian" and "I eat chicken now" both sit in the store. The model sees both and guesses. mem0 resolves the contradiction so retrieval returns one coherent fact.

> **Implementation note:** mem0's open-source and platform versions may differ slightly in async behavior and reconciliation internals. The *semantic contract* for MemoryMate is unchanged: `add()` keeps the memory store consistent; `search()` returns conflict-free, relevant facts.

### Read path: `search()`

```text
Query In (current user message)
        │
        ▼
┌───────────────────┐
│  1. PREPROCESSING  │  Lemmatize keywords, extract entities from query
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  2. PARALLEL SCORE │  Vector similarity (semantic)
│                    │  BM25 keyword match
│                    │  Entity graph boost
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  3. FUSION + RANK  │  Combine scores → top-k results
│     (optional      │  Optional reranker for precision
│      rerank)       │
└─────────┬─────────┘
          │
          ▼
    Ranked memory list (with scores)
```

### Default search parameters

| Parameter | Recommended for MemoryMate | Rationale |
| --- | --- | --- |
| `top_k` | 3–5 | Keeps prompt small; masterclass demo uses ~3 |
| `threshold` | 0.1 (platform default) | Filters low-relevance noise |
| `rerank` | `False` for dev, `True` for prod | Trade latency for precision |
| `filters` | `{"user_id": "<id>"}` | Strict user isolation |

### Memory object shape

Each retrieved memory looks like:

```json
{
  "id": "mem_abc123",
  "memory": "User is saving for a trip to Japan",
  "user_id": "priya",
  "score": 0.87,
  "categories": ["goals", "travel"],
  "created_at": "2026-06-01T10:00:00Z",
  "updated_at": "2026-06-07T14:30:00Z",
  "metadata": { "source": "chat" }
}
```

---

## Layered Capabilities

The masterclass builds MemoryMate in five layers. Each layer adds one capability without rewriting the previous ones.

### Layer 1 — Persistent Identity

**Capability:** Agent remembers the user after process restart.

| Aspect | Design |
| --- | --- |
| Scope key | `user_id` (stable string, e.g. `"priya"`) |
| Persistence | mem0 vector store on disk (OSS) or cloud (Platform) |
| Agent change | Add `search()` before LLM, `add()` after LLM |
| Demo script | Session 1: introduce self → close browser. Session 2: reopen UI, ask "what do you know about me?" |

```text
Session 1                          Session 2 (server restarted, new browser tab)
─────────                          ─────────────────────────────────────────────
add(user_id="priya")               search(user_id="priya")
  → ADD name, diet, goal             → retrieves all three facts
[close browser / stop server]      [agent answers from memories]
[vector store persists on disk]
```

### Layer 2 — Self-Updating Memory

**Capability:** Contradictory facts trigger UPDATE/DELETE, not duplicate storage.

| Aspect | Design |
| --- | --- |
| Trigger | User states a fact that conflicts with an existing memory |
| mem0 action | Reconciliation pipeline on `add()` |
| Agent change | None — behavior emerges from mem0 |
| Demo script | "I'm vegetarian" → restart server → "I eat chicken now" → verify single diet fact in UI sidebar |

```text
Before:  [diet=vegetarian]  [goal=Japan trip]
User:    "I started eating chicken"
After:   [diet=eats chicken]  [goal=Japan trip]   ← vegetarian removed/updated
```

### Layer 3 — Semantic Recall

**Capability:** Indirect questions retrieve the right memory by meaning.

| Aspect | Design |
| --- | --- |
| Mechanism | Embedding similarity + hybrid scoring in `search()` |
| Agent change | None — query is the user's natural language message |
| Demo script | "What should I pack for my vacation?" → retrieves Japan trip goal without keyword "Japan" |

**Contrast with naive RAG:** mem0 retrieves *consolidated facts*, not raw chat chunks. One memory per fact, reconciled — not ten overlapping transcript snippets.

### Layer 4 — Tool Use + Memory

**Capability:** Memories shape *how* tools are called, not just chat text.

| Aspect | Design |
| --- | --- |
| Tools | Calculator, scheduler (or similar) |
| Flow | Memories in system prompt → LLM picks tool + args informed by memories |
| Agent change | Add tool registry + execution loop |
| Demo script | "Set a reminder 30 days before my Japan trip" — memory provides trip context; scheduler tool receives computed date |

```text
search() → "goal=Japan trip in December"
LLM decides → schedule_reminder(date="Nov 1", message="Japan trip prep")
tool executes → confirmation returned to user
add() → may store "wants reminder before Japan trip"
```

### Layer 5 (Stretch) — Graph Memory

**Capability:** Reason over relationships between entities (people, places, preferences).

| Aspect | Design |
| --- | --- |
| Mechanism | mem0 entity store + graph memory features |
| Use case | "Who did I say I'd travel with?" links `Priya → travels_with → Alex` |
| Agent change | Optional: format graph-aware context in prompt |

---

## Tool Use and Memory-Conditioned Actions

### Tool definition pattern

```python
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_reminder",
            "description": "Schedule a reminder at a specific date/time",
            "parameters": {
                "type": "object",
                "properties": {
                    "datetime": {"type": "string", "description": "ISO 8601 datetime"},
                    "message": {"type": "string"}
                },
                "required": ["datetime", "message"]
            }
        }
    }
]
```

### Tool execution loop

```text
LLM response
    │
    ├─ no tool_calls ──▶ return text to user
    │
    └─ tool_calls ──▶ for each call:
                          execute tool
                          append tool result to messages
                      call LLM again with tool results
                      return final text to user
```

Memory influences tool use **indirectly** — by enriching the system prompt before the first LLM call. The LLM never reads the vector store directly.

---

## Data Flow Walkthroughs

### Walkthrough 1: First meeting (Session 1)

```text
User: "Hi, I'm Priya. I'm vegetarian and saving for a trip to Japan."

1. search("Hi, I'm Priya...", user_id="priya")
   → [] (no prior memories)

2. LLM generates:
   "Got it, Priya — noted that you're vegetarian and saving for Japan."

3. add([user turn, assistant turn], user_id="priya")
   → EXTRACT: name=Priya, diet=vegetarian, goal=Japan trip
   → RECONCILE: ADD × 3
   → STORE: 3 vectors in Qdrant

4. Return response to user
```

### Walkthrough 2: Contradiction + semantic recall (Session 2)

```text
User: "Actually I started eating chicken. Suggest a dinner for tonight."

1. search("Actually I started eating chicken...", user_id="priya")
   → [{memory: "Saving for trip to Japan", score: 0.72},
      {memory: "Name is Priya", score: 0.65},
      {memory: "User is vegetarian", score: 0.81}]

2. LLM (with memories in system prompt) generates:
   "Thanks for the update! How about one-pan chicken teriyaki —
    keeps your Japan trip in mind."

3. add([user turn, assistant turn], user_id="priya")
   → EXTRACT: diet=eats chicken
   → RECONCILE: UPDATE diet=vegetarian → diet=eats chicken
   → STORE: updated vector

4. Return response
```

### Walkthrough 3: Memory-driven tool call

```text
User: "Remind me 2 weeks before my Japan trip to book flights."

1. search(...) → retrieves Japan trip goal + any stored dates

2. LLM with tools:
   tool_call: schedule_reminder(
     datetime="2026-11-15T09:00:00",
     message="Book flights for Japan trip"
   )

3. Tool executes → returns "Reminder scheduled"

4. LLM final: "Done — I'll remind you on Nov 15 to book flights for Japan."

5. add(...) → may ADD "wants flight booking reminder before Japan trip"
```

---

## Proposed Project Structure

```text
masterclass/
├── docs/
│   ├── problemStatement.md      # Masterclass brief
│   └── architecture.md          # This document
├── src/
│   └── memorymate/
│       ├── __init__.py
│       ├── agent.py               # Core agent loop
│       ├── memory.py              # mem0 client wrapper + formatting
│       ├── llm.py                 # Groq client (chat + tool calling)
│       ├── prompts.py             # System prompt templates
│       ├── api.py                 # FastAPI app + /api/chat routes
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── calculator.py
│       │   └── scheduler.py
│       └── cli.py                 # Optional REPL for terminal debugging
├── static/
│   ├── index.html                 # Chat UI
│   ├── style.css                  # Layout and message bubbles
│   └── app.js                     # Fetch /api/chat, render thread
├── config/
│   └── mem0_config.yaml           # Groq LLM + embedder configuration
├── scripts/
│   ├── demo_session1.py           # Scripted demo: first meeting
│   └── demo_session2.py           # Scripted demo: contradiction
├── tests/
│   ├── test_agent_loop.py
│   ├── test_api.py
│   └── test_memory_integration.py
├── .env.example                   # GROQ_API_KEY, etc.
├── pyproject.toml                 # Dependencies: mem0ai, groq, fastapi, sentence-transformers, etc.
└── README.md                      # Setup and run instructions
```

### Module responsibilities

| Module | Responsibility |
| --- | --- |
| `agent.py` | Orchestrates search → prompt → Groq → tools → add |
| `memory.py` | Thin wrapper: `search_memories()`, `store_turn()`, `format_for_prompt()` |
| `llm.py` | Groq chat completions + tool-calling interface |
| `prompts.py` | System prompt with memory injection slot |
| `api.py` | FastAPI server; mounts static UI; exposes `/api/chat` |
| `static/app.js` | Browser chat client; persists `user_id` in localStorage |
| `cli.py` | Optional REPL fallback for headless debugging |

---

## Configuration and Deployment

### Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Agent chat + mem0 extraction/reconciliation |
| `MEM0_API_KEY` | Platform only | Managed mem0 authentication |
| `MEMORYMATE_USER_ID` | Optional | Default `user_id` pre-filled in the web UI |
| `MEMORYMATE_HOST` | Optional | API bind host (default `127.0.0.1`) |
| `MEMORYMATE_PORT` | Optional | API port (default `8000`) |

### MemoryMate stack (Groq + mem0 OSS)

| Component | Provider | Model / store |
| --- | --- | --- |
| Agent chat + tools | Groq | `llama-3.3-70b-versatile` |
| mem0 extraction + reconciliation | Groq | `llama-3.3-70b-versatile` |
| Embeddings | HuggingFace (local) | `multi-qa-MiniLM-L6-cos-v1` (384-dim) |
| Vector store | Qdrant | `./data/qdrant` (persistent across restarts) |
| History | SQLite | `~/.mem0/history.db` |
| Web server | FastAPI + Uvicorn | `http://localhost:8000` |

### mem0 configuration (Groq LLM + local embedder)

```python
import os
from mem0 import Memory

os.environ["GROQ_API_KEY"] = "..."

config = {
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "path": "./data/qdrant",
            "embedding_model_dims": 384,
        }
    },
    "llm": {
        "provider": "groq",
        "config": {
            "model": "llama-3.3-70b-versatile",
            "temperature": 0.1,
            "max_tokens": 2000,
        }
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "multi-qa-MiniLM-L6-cos-v1",
            "embedding_dims": 384,
        }
    }
}
memory = Memory.from_config(config)
```

Equivalent `config/mem0_config.yaml`:

```yaml
vector_store:
  provider: qdrant
  config:
    path: ./data/qdrant
    embedding_model_dims: 384

llm:
  provider: groq
  config:
    model: llama-3.3-70b-versatile
    temperature: 0.1
    max_tokens: 2000

embedder:
  provider: huggingface
  config:
    model: multi-qa-MiniLM-L6-cos-v1
    embedding_dims: 384
```

### Running the app

```bash
# Install dependencies
pip install mem0ai groq fastapi uvicorn python-dotenv sentence-transformers

# Start the web UI + API
uvicorn memorymate.api:app --reload --port 8000

# Open http://localhost:8000 in a browser
```

### Deployment topology

```text
Option A: Local dev (masterclass default)
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│ Browser  │────▶│ FastAPI  │────▶│  mem0    │────▶│  Qdrant  │
│ (chat UI)│     │ + Agent  │     │  (OSS)   │     │  (local) │
└──────────┘     └────┬─────┘     └────┬─────┘     └──────────┘
                      │                │
                      ▼                ├──────────────────┐
               ┌──────────┐             ▼                  ▼
               │   Groq   │      ┌────────────┐    ┌────────────┐
               │  (LLM)   │      │   Groq     │    │ HuggingFace│
               │ chat+tools│     │ extract +  │    │  (local    │
               └──────────┘      │ reconcile  │    │  embedder) │
                                 └────────────┘    └────────────┘

Option B: Managed mem0 platform
┌──────────┐     ┌──────────┐     ┌──────────┐
│ Browser  │────▶│ FastAPI  │────▶│  mem0    │
│          │     │ + Agent  │     │ Platform │
└──────────┘     └────┬─────┘     └──────────┘
                      │
                      ▼
               ┌──────────┐
               │   Groq   │
               └──────────┘
```

---

## Security, Privacy, and Multi-Tenancy

### User isolation

All memory operations **must** include `user_id` in filters:

```python
# Correct — isolated to one user
memory.search(query, filters={"user_id": user_id})
memory.add(messages, user_id=user_id)

# Dangerous — never omit user_id in multi-user deployments
memory.search(query)  # undefined scope
```

### Scoping dimensions

mem0 supports four isolation dimensions:

| Dimension | Field | MemoryMate usage |
| --- | --- | --- |
| User | `user_id` | **Primary** — all durable facts |
| Session | `run_id` | Optional — ephemeral task context |
| Agent | `agent_id` | Stretch — multi-agent shared memory |
| App | `app_id` | Stretch — multi-tenant products |

### Implicit null scoping

Searching with only `user_id` returns memories where `agent_id`, `app_id`, and `run_id` are null — preventing accidental cross-scope leakage.

### Data sensitivity

| Concern | Mitigation |
| --- | --- |
| PII in memories | mem0 stores extracted facts; review via `get_all()` or dashboard |
| API key exposure | `.env` file, never committed; `.env.example` for template |
| Memory deletion | `delete()`, `delete_all(filters=...)` for GDPR-style erasure |

---

## Observability and Debugging

### What to log per turn

| Event | Fields |
| --- | --- |
| `memory.search` | query, user_id, result count, top scores |
| `llm.request` | model, token count (input) |
| `tool.execute` | tool name, args, result status |
| `memory.add` | user_id, event_id (if async), extracted fact count |
| `llm.response` | token count (output), latency |

### Debugging reconciliation

To inspect what mem0 stored after a turn:

```python
all_memories = memory.get_all(filters={"user_id": "priya"})
for m in all_memories["results"]:
    print(f"[{m['id']}] {m['memory']} (updated: {m['updated_at']})")
```

### Masterclass "narration hook"

After each demo step, print what happened inside mem0:

```text
[mem0] EXTRACT → ADD: name=Priya, diet=vegetarian, goal=Japan trip
[mem0] RECONCILE → UPDATE: diet=vegetarian → diet=eats chicken
[mem0] RETRIEVE → goal=Japan trip (score=0.87)
```

This can be implemented via logging in `memory.py` or by inspecting `add()` return payloads.

---

## Performance and Cost Model

### Why mem0 beats full-history prompting

| Metric | Full history in prompt | MemoryMate + mem0 |
| --- | --- | --- |
| Input tokens per turn | O(total history) | O(top-k memories) ≈ constant |
| Latency | Grows with history | ~flat (~100–150ms search + LLM) |
| Fact consistency | Degrades (contradictions) | Reconciliation on write |
| Cross-session | Must externalize history | Native via vector store |

### Typical latencies

| Operation | Latency |
| --- | --- |
| `search()` (hybrid) | ~100–150 ms |
| `search()` + rerank | +150–200 ms |
| `add()` (async) | < 50 ms API response; background processing |
| Groq chat turn | ~200 ms – 1 s (fast LPU inference; model dependent) |
| End-to-end UI response | ~300 ms – 2 s (search + Groq + add) |

### Cost drivers

1. **LLM chat calls** — one per turn (+ extra for tool loops)
2. **mem0 extraction** — one LLM call per `add()` (inside mem0)
3. **Embeddings** — one per new/updated fact (inside mem0)
4. **NOT charged:** re-sending old memories as raw tokens every turn

---

## Stretch Goals

### Graph memory

Enable relationship-aware reasoning:

```text
(Priya) ──saving_for──▶ (Japan trip)
(Priya) ──diet──▶ (eats chicken)
(Priya) ──traveling_with──▶ (Alex)
```

Architecture impact: mem0's entity store surfaces linked entities during retrieval; prompt builder may format relationships explicitly.

### Multi-agent shared memory

```python
# Agent A writes
memory.add(messages, user_id="priya", agent_id="planner")

# Agent B reads (use OR filters for cross-agent recall)
memory.search(query, filters={"OR": [{"user_id": "priya"}]})
```

### Scoped memory layers

```python
# Long-term user preferences
memory.add(messages, user_id="priya")

# Ephemeral session context
memory.add(messages, user_id="priya", run_id=session_id)

# Cleanup after session
memory.delete_all(run_id=session_id)
```

### Self-hosted vector store

Point Qdrant, Postgres (pgvector), or Milvus via `Memory.from_config()` for full data ownership. See [mem0 configuration docs](https://docs.mem0.ai/open-source/python-quickstart).

---

## Design Decisions and Trade-offs

| Decision | Choice | Rationale | Trade-off |
| --- | --- | --- | --- |
| Memory backend | mem0 (not hand-rolled RAG) | Extraction + reconciliation + retrieval in one SDK | External dependency |
| Interface | Basic web chat UI + FastAPI | Accessible for live demo; no terminal required | Still single-user; no auth |
| LLM provider | Groq | Very fast inference; free tier friendly for workshops | Groq has no embedding API — local HuggingFace embedder used |
| User scoping | `user_id` only (Layers 1–4) | Simplest mental model for persistence | No session-level ephemeral memory until stretch |
| Tool personalization | Prompt injection (not tool-side memory reads) | Keeps tools stateless and testable | LLM must correctly use memories |
| Async `add()` | Accept eventual consistency | Lower perceived latency | Next turn may not see just-written fact instantly |
| OSS vs Platform | OSS for masterclass | Works offline with local Qdrant; no signup friction | No managed dashboard/webhooks |

### When *not* to use mem0

- **Static knowledge bases** (docs, manuals) → use document RAG, not conversational memory
- **Exact transcript replay** → use a message store, not fact extraction
- **Sub-millisecond reads** → vector search adds ~100ms; use in-memory cache for hot facts

---

## Summary

MemoryMate is a thin orchestration layer around two primitives — `search()` and `add()` — that turns a stateless LLM into a stateful personal assistant. The architecture deliberately keeps agent code small and pushes extraction, reconciliation, embedding, and hybrid retrieval into mem0.

```text
┌────────────────────────────────────────────────────────┐
│  Web UI     = Chat interface (browser)                 │
│  FastAPI    = HTTP API boundary                        │
│  MemoryMate = Agent Loop + Tools                       │
│  mem0       = Memory Layer (extract, reconcile, recall) │
│  Groq       = Fast LLM inference + tool selection      │
│  Vector DB  = Durable, semantic, user-scoped storage    │
└────────────────────────────────────────────────────────┘
```

Build order: **persistent identity → self-updating facts → semantic recall → memory-driven tools → graph memory**. Each layer is independently demoable and adds one irreplaceable capability that a stateless chatbot cannot replicate.

---

## References

- [Problem Statement](./problemStatement.md) — Masterclass brief and demo script
- [mem0 Documentation](https://docs.mem0.ai)
- [mem0 Python Quickstart](https://docs.mem0.ai/open-source/python-quickstart)
- [mem0 Groq LLM Configuration](https://docs.mem0.ai/components/llms/models/groq)
- [mem0 Platform Architecture](https://github.com/mem0ai/mem0/blob/main/skills/mem0/references/architecture.md)
- [Groq Console](https://console.groq.com) — API keys and model availability
- [mem0.ai](https://mem0.ai)
