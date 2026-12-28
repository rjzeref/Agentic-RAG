# Agentic RAG — Deep Agents Notes

A structured reference covering **Deep Agents** (`deepagents` / `create_deep_agent`), how they differ from shallow ReAct agents, their four core pillars (planning, virtual filesystem / context offloading, subagents, detailed prompting), and architecture diagrams.

---

## Table of Contents
1. [2026-12-28 — What Are Deep Agents?](#2026-12-28--what-are-deep-agents)
   - [Why Shallow Agents Break on Long Tasks](#why-shallow-agents-break-on-long-tasks)
   - [Shallow (ReAct) Agents vs Deep Agents](#shallow-react-agents-vs-deep-agents)
2. [Architecture Diagram — Deep Agent System](#architecture-diagram--deep-agent-system)
3. [The 4 Core Pillars of Deep Agents](#the-4-core-pillars-of-deep-agents)
   - [1. Planning (`write_todos` / `TodoListMiddleware`)](#1-planning-write_todos--todolistmiddleware)
   - [2. Virtual Filesystem & Context Offloading](#2-virtual-filesystem--context-offloading)
   - [3. Subagents & Context Isolation (`task`)](#3-subagents--context-isolation-task)
   - [4. Detailed System Prompt & Durable Execution](#4-detailed-system-prompt--durable-execution)
4. [Advantages & Limitations](#advantages--limitations)
5. [When to Use Deep Agents](#when-to-use-deep-agents)
6. [Quick-Start Reference (`create_deep_agent`)](#quick-start-reference-create_deep_agent)
7. [2026-12-29 — Hands-On Implementation (`src/Deep_Agents/deep-_agent.ipynb`)](#2026-12-29--hands-on-implementation-srcdeep_agentsdeep-_agentipynb)
   - [1. Environment Setup & `print_trace`](#1-environment-setup--print_trace)
   - [2. Basic Deep Agent (`StateBackend` + `TodoListMiddleware`)](#2-basic-deep-agent-statebackend--todolistmiddleware)
   - [3. Persistent `FilesystemBackend` + Subagents (`researcher` & `reviewer`)](#3-persistent-filesystembackend--subagents-researcher--reviewer)
   - [4. Multi-Turn Follow-Up (`InMemorySaver`) & Generated Report](#4-multi-turn-follow-up-inmemorysaver--generated-report)
8. [Troubleshooting Summary](#troubleshooting-summary)

---

## 2026-12-28 — What Are Deep Agents?

A **Deep Agent** is an autonomous agent harness built on top of **LangGraph** (`deepagents` / `create_deep_agent`) designed for **long-horizon, multi-step tasks**—like deep research, large codebase refactors, and multi-document report generation.

Instead of relying on a single "LLM calls tool in a loop" (ReAct) prompt, Deep Agents combine **four built-in capabilities** inspired by systems like *Claude Code* and *Deep Research*:
1. **Explicit planning** (`write_todos` checklist)
2. **Virtual filesystem / context offloading** (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`)
3. **Subagent delegation & context isolation** (`task` tool)
4. **Detailed system prompting + durable LangGraph execution** (checkpointing, streaming, state persistence)

### Why Shallow Agents Break on Long Tasks
- **Context bloat ("lost in the middle"):** Huge tool outputs (web scrapes, API JSONs, long PDFs) quickly flood the context window and degrade reasoning.
- **No persistent plan:** After 10–15 steps, a basic ReAct loop forgets its original goal, repeats work, or skips requirements.
- **No context quarantine:** Every intermediate search result and retry stays stuffed inside the main conversation history.
- **Fragile instruction following:** Short prompts don't specify *how* to decompose work, verify findings, or use tools systematically.

### Shallow (ReAct) Agents vs Deep Agents

| Aspect | Shallow Agent (Basic ReAct) | Deep Agent (`create_deep_agent`) |
| :--- | :--- | :--- |
| **Loop style** | Single LLM → tool → LLM loop | Planned, multi-step orchestration on LangGraph |
| **Task planning** | Implicit (kept in prompt/thought) | Explicit **`write_todos`** checklist (`pending`, `in_progress`, `completed`) |
| **Memory / scratchpad** | Everything lives inside chat messages | **Virtual filesystem** (`ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`, `delete`) |
| **Large tool outputs** | Stuffed into context window (causes bloat) | **Auto-offloaded** to files; context keeps a path + preview |
| **Sub-task delegation** | None (one shared context) | **Subagents** via `task` tool with isolated context windows |
| **System prompt** | Short, high-level role | Detailed workflow rules, tool instructions, and verification guidance |
| **Execution durability** | Typically single short run | Built on **LangGraph** (checkpointing, streaming, resumable state) |
| **Best for** | Simple Q&A, 1–3 tool calls | Deep research, coding, analysis, multi-step autonomous workflows |

---

## Architecture Diagram — Deep Agent System

```mermaid
flowchart TD
    U["User Goal\n(Complex Multi-Step Task)"] --> M["Main Deep Agent\n(Orchestrator / Supervisor)\n+ Detailed System Prompt"]

    subgraph Harness["Built-in Deep Agent Harness (on LangGraph)"]
        direction LR
        P["1. Planning\nwrite_todos\n(pending / in_progress / completed)"]
        FS["2. Virtual Filesystem\nls / read_file / write_file\nedit_file / delete / glob / grep"]
        SA["3. Subagent Spawner\ntask tool\n(Context Isolation)"]
    end

    M <-->|"Track & update steps"| P
    M <-->|"Offload large outputs\n& read/write scratchpad"| FS
    M -->|"Delegate sub-task\n(fresh context)"| SA

    SA --> S1["Subagent A\n(e.g., Researcher)\nIsolated Context"]
    SA --> S2["Subagent B\n(e.g., Code Reviewer)\nIsolated Context"]

    S1 <--> T["External Tools\n(Web Search, MCP, RAG, APIs)"]
    S2 <--> T
    S1 -->|"Concise summary only"| M
    S2 -->|"Concise summary only"| M

    M --> OUT["Final Synthesized Result\n(Grounded, Verified, Complete)"]

    classDef userBox fill:#f2f0ea,stroke:#b8b4a8,color:#222
    classDef mainBox fill:#e8f2fc,stroke:#6c9bcf,color:#1a365d
    classDef pillarBox fill:#e6f6ef,stroke:#58a883,color:#164230
    classDef subBox fill:#fff4e6,stroke:#d99b52,color:#5c3a12
    classDef harnessGroup fill:#f7fcf9,stroke:#b7dfc9,color:#164230

    class U,OUT userBox
    class M mainBox
    class P,FS,SA pillarBox
    class S1,S2,T subBox
    class Harness harnessGroup
```

---

## The 4 Core Pillars of Deep Agents

### 1. Planning (`write_todos` / `TodoListMiddleware`)
- Gives the agent an explicit **structured task list** (`pending`, `in_progress`, `completed`) via `write_todos` (provided by `TodoListMiddleware`).
- **Why it matters:** Keeps long-horizon tasks anchored, prevents skipped steps, and lets the agent **re-plan dynamically** as it discovers new facts.
- **Mental model:** It's a live checklist/working memory rather than relying on the LLM to remember step 4 out of 12 inside raw message history.

### 2. Virtual Filesystem & Context Offloading
- Provides built-in file tools: **`ls`**, **`read_file`**, **`write_file`**, **`edit_file`**, **`delete`**, **`glob`**, and **`grep`**.
- **Automatic context offloading:** When a tool output exceeds a large token threshold (e.g., >20,000 tokens), the harness writes the full payload to the virtual filesystem and replaces it in the message history with a **file path reference + short preview**. The agent can read/search just the slice it needs later.
- **Pluggable storage backends:**
  - **In-memory** (default for quick experiments)
  - **Local disk** (persisted files on your machine)
  - **LangGraph Store** (cross-thread persistent memory)
  - **Sandboxed runtimes** (isolated execution environments)
- **Scoping access:** Can restrict tools via `FilesystemMiddleware` (e.g., read-only `["read_file", "ls", "grep"]`).

### 3. Subagents & Context Isolation (`task`)
- The main agent delegates focused sub-tasks through the **`task` tool**.
- **Context quarantine:** Each subagent runs in its **own fresh, isolated context window**. All its noisy intermediate tool calls, failed searches, and raw pages stay inside the subagent—only a **clean, concise summary** returns to the main agent.
- **Default + custom subagents:**
  - Includes a default **general-purpose subagent** out of the box.
  - You can define specialized subagents via the `subagents=[...]` list with custom `name`, `description`, `system_prompt`, and optional `tools`.
- **Example split:** Main agent plans a competitive analysis → spawns *Researcher* subagent per company → merges summaries → spawns *Reviewer* subagent to fact-check citations.

### 4. Detailed System Prompt & Durable Execution
- Deep Agents pair strong **opinionated instructions** (when to plan, how to break down work, how to offload notes to files, when to delegate vs act directly) with **LangGraph's durable runtime** (state checkpointing, streaming, human-in-the-loop interrupts).

---

## Advantages & Limitations

### Advantages
- **Handles long-horizon tasks reliably:** Planning + filesystem prevents goal drift and context overflow.
- **Cleaner main context:** Context offloading and subagent quarantine keep the orchestrator sharp and accurate.
- **Modular & specialized:** Easy to plug in focused subagents (research, coding, QA, RAG) with scoped tools/prompts.
- **Out-of-the-box primitives:** No need to hand-roll todo state, file tools, or subagent graphs from scratch.
- **Durable & observable:** Inherits LangGraph checkpointing, streaming, and tracing (e.g., LangSmith).

### Limitations
- **Higher latency & token cost:** Multiple planning calls, file reads/writes, and subagent runs cost significantly more than a shallow agent.
- **Overkill for simple tasks:** Don't use a Deep Agent for a 1-step lookup or FAQ query where `create_agent` or a single chain is faster and cheaper.
- **Harder to debug:** Nested subagent traces and virtual file mutations require good observability (LangSmith / logging).
- **Requires careful scoping:** Over-granting write/delete/shell tools without sandboxing or middleware restrictions increases risk.
- **Model capability sensitive:** Planning and delegation work best with strong tool-calling and reasoning models; weaker models can loop, over-plan, or delegate poorly.

---

## When to Use Deep Agents

**Use a Shallow Agent (`create_agent`) when:**
- The task finishes in **1–3 tool calls**
- Context easily fits inside one window
- Low latency and low cost matter most

**Use a Deep Agent (`create_deep_agent`) when:**
- The task requires **many sequential steps** and intermediate artifacts (reports, multi-file code, deep research)
- Tool outputs are **large** (long docs, web crawls, database dumps) and would bloat context
- Work splits cleanly into **isolated sub-tasks** (researcher, analyst, reviewer)
- You want **built-in planning, scratchpad storage, and LangGraph durability**

---

## Quick-Start Reference (`create_deep_agent`)

> **Status:** Reference pattern for `deepagents>=0.7.58` + `langchain>=1.5.2` (where `TodoListMiddleware` is imported from `langchain.agents.middleware`).

```python
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

agent = create_deep_agent(
    model="groq:openai/gpt-oss-20b",  # or any supported provider model string
    system_prompt="You are an autonomous research assistant. Plan steps carefully and save intermediate notes to files.",
    middleware=[TodoListMiddleware()],
    subagents=[
        {
            "name": "researcher",
            "description": "Gathers detailed facts and returns a concise cited summary.",
            "system_prompt": "Research the assigned topic thoroughly and return only verified key findings.",
        }
    ],
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Plan and write a concise comparison of Vector RAG vs PageIndex RAG.",
            }
        ]
    }
)
print(result["messages"][-1].content)
```

*(Note: verify whether `TodoListMiddleware` is already enabled by default in the installed `deepagents` version when you install it so it isn't duplicated.)*

---

## 2026-12-29 — Hands-On Implementation (`src/Deep_Agents/deep-_agent.ipynb`)

Implemented a full progressive Deep Agent notebook using **`deepagents>=0.7.58`**, **`langchain>=1.5.2`**, and **Groq** on Windows (PowerShell, working directory `src/Deep_Agents/`).

- **Dependencies installed:** `deepagents>=0.7.58` (`uv add deepagents`; added to `pyproject.toml` and `requirements.txt`).
- **Env vars required (`.env`):** `GROQ_API_KEY` *(never hardcode keys in notebooks)*.
- **Model note:** Started with `openai/gpt-oss-20b`, then switched to **`llama-3.3-70b-versatile`** for stronger nested tool-calling reliability.
- **Note on `TodoListMiddleware`:** In `deepagents 0.7.58` + `langchain 1.5.2`, `create_deep_agent` does **not** attach `TodoListMiddleware` by default — import it from **`langchain.agents.middleware`** and pass `middleware=[TodoListMiddleware()]`.

### 1. Environment Setup & `print_trace`

```python
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

print("Groq key loaded:", "OK" if os.environ["GROQ_API_KEY"] else "Missing!")

llm = ChatGroq(model="llama-3.3-70b-versatile")
```

Helper `print_trace(result)` logs every tool call (`write_todos`, `write_file`, `task`, etc.), `todos`, virtual `files` (for `StateBackend`), and the final message content.

### 2. Basic Deep Agent (`StateBackend` + `TodoListMiddleware`)

```python
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

basic_agent = create_deep_agent(
    model=llm,
    middleware=[TodoListMiddleware()],
    system_prompt=(
        "You are a helpful AI research assistant. "
        "For multi-step tasks: (1) call `write_todos` first to plan your steps, "
        "(2) save intermediate drafts to the virtual filesystem with `write_file`, "
        "(3) update todo statuses as you finish each step, and "
        "(4) return a concise final summary referencing any files you created."
    ),
)
```

Observed output (`run-basic`):

```text
TOOL TRACE:
  -> write_todos({'todos': [{'content': 'Draft markdown comparison table and notes for Shallow ReAct Agents vs Deep Agents', 'status': 'in_progress'}]})
  -> write_file({'content': '# Shallow ReAct Agents vs Deep Agents\n\n## Comparison Table\n\n| Feature | Shallow ReAct Agents | Deep Agents |\n|---------|----------------------...)
  -> write_todos({'todos': [{'content': 'Draft markdown comparison table and notes for Shallow ReAct Agents vs Deep Agents', 'status': 'completed'}]})

TODOS:
  [completed] Draft markdown comparison table and notes for Shallow ReAct Agents vs Deep Agents

VIRTUAL FILES (StateBackend):
  - /notes/agent_comparison.md

FINAL ANSWER:
- **Shallow ReAct Agents** are lightweight, explicitly-traceable pipelines that excel at short, interpretable reasoning chains with fast inference and low resource use.
- **Deep Agents** employ complex, multi-step reasoning structures (hierarchical or graph-based) that enable long-term planning, sophisticated error recovery, and integration of rich external knowledge, at the cost of higher latency and computational demand.
- Choose **Shallow ReAct** for quick, transparent tasks and **Deep Agents** when the problem requires deep, multi-modal reasoning or extensive domain knowledge.
```

### 3. Persistent `FilesystemBackend` + Subagents (`researcher` & `reviewer`)

```python
from deepagents.backends import FilesystemBackend
from langchain.tools import tool
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver

WORKSPACE_DIR = Path("workspace")
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
fs_backend = FilesystemBackend(root_dir=WORKSPACE_DIR, virtual_mode=True)

LEARNINGS_DIR = Path("../../learnings").resolve()
ddg = DuckDuckGoSearchAPIWrapper(max_results=3)

# Custom tools: list_learning_notes, read_learning_note(filename), web_search(query)
researcher_subagent = {
    "name": "researcher",
    "description": "Reads course learning notes or runs web searches in an isolated context and returns concise cited takeaways.",
    "tools": [list_learning_notes, read_learning_note, web_search],
    "system_prompt": (
        "You are a thorough research subagent. "
        "Learning notes like `5-rag.md` and `6-index-rag.md` live outside the virtual workspace — "
        "use `list_learning_notes` / `read_learning_note` directly (do NOT call `grep`/`glob`/`ls` to find them). "
        "Use `web_search` only if asked. "
        "Return ONLY a clean, structured, concise summary with filename citations — no raw dumps."
    ),
}

reviewer_subagent = {
    "name": "reviewer",
    "description": "Reviews a draft markdown file in the workspace for clarity, accuracy, missing trade-offs, and structure.",
    "system_prompt": (
        "You are a strict technical editor. Read the requested file using `read_file` and return "
        "3-5 concise, actionable improvements. Do not rewrite the file unless explicitly asked."
    ),
}

checkpointer = InMemorySaver()
deep_agent = create_deep_agent(
    model=llm,
    tools=[list_learning_notes],
    subagents=[researcher_subagent, reviewer_subagent],
    middleware=[TodoListMiddleware()],
    backend=fs_backend,
    checkpointer=checkpointer,
    system_prompt=(
        "You are a lead AI architect coordinating a documentation task.\n"
        "Important: Course notes (like `5-rag.md`, `6-index-rag.md`) live OUTSIDE the workspace — "
        "do NOT use `ls`, `glob`, or `grep` to search for them. Always delegate reading them to the `researcher` subagent via `task`.\n"
        "Follow this workflow:\n"
        "1. Plan your steps with `write_todos`.\n"
        "2. Delegate reading and summarizing course notes to the `researcher` subagent using `task`.\n"
        "3. Write the final structured markdown report to `/reports/...` in the workspace using `write_file`.\n"
        "4. Ask the `reviewer` subagent via `task` to critique your draft, then apply any high-value fixes with `edit_file`.\n"
        "5. Mark todos completed and return a concise summary with the saved file path."
    ),
)
```

### 4. Multi-Turn Follow-Up (`InMemorySaver`) & Generated Report

- With `config = {"configurable": {"thread_id": "deep-agent-demo-1"}}`, `InMemorySaver` preserves the plan, subagent outputs, and saved file path across turns.
- Verified artifact generated on disk: **`src/Deep_Agents/workspace/reports/rag_comparison.md`** (78 lines) containing:
  1. Architectural & Conceptual Overview (`5-rag.md` vs `6-index-rag.md`)
  2. Comprehensive Comparison Matrix
  3. Decision Framework: When to Use Which?
  4. Key Gotchas Observed in Practice (`chunk_overlap`, `get_tree` vs `get_ocr`, `seen_pages` deduplication, `.env` hygiene)
  5. *Which Should a Beginner Build First?* (added via multi-turn follow-up edit)

---

## Troubleshooting Summary

| Observed Issue | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'deepagents'` | Package not yet installed in `.venv`. | Installed with `uv add deepagents` (`deepagents>=0.7.58`). |
| `TodoListMiddleware` not found in `deepagents.middleware` / missing `write_todos` | In `deepagents 0.7.58` + `langchain 1.5.2`, it lives in `langchain.agents.middleware` and is not attached by default. | Import from `langchain.agents.middleware` and pass `middleware=[TodoListMiddleware()]`. |
| `BadRequestError: parameters for tool grep did not match schema: missing properties: 'pattern'` | Main agent tried to locate `5-rag.md` inside `workspace/` using `grep(glob="**/5-rag.md", path="/")` without required `pattern`. | Updated `deep_agent` and `researcher` prompts to state course notes live outside `workspace/` and must be read via `read_learning_note` (no `ls`/`glob`/`grep`). |
| `BadRequestError: Failed to parse tool call arguments as JSON` (`..."}]})"}`) | Stray `)` in `write_todos` JSON arguments from Groq strict tool validation (observed on `openai/gpt-oss-20b` and again on cell exec 14). | Switch to a stronger tool-calling model (`llama-3.3-70b-versatile`, `gpt-4o-mini`, or Gemini) and/or set `temperature=0`. |
| Companion theory note created | Started the **Guardrails** module alongside Deep Agents. | Created [9-guardrails.md](9-guardrails.md) covering defense-in-depth layers, attacks, and built-in `langchain 1.5.2` guardrail middleware. |
