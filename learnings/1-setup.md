# Agentic RAG — Course Study Notes

A structured reference log of concepts, setup commands, documentation, and resources from the course.

---

## Table of Contents
1. [Course Documentation & References](#course-documentation--references)
2. [Setup & Repositories](#setup--repositories)
3. [Python Environment Setup (`uv`)](#python-environment-setup-uv)
4. [API Keys & Dashboards](#api-keys--dashboards)
5. [2026-12-02 — Session Learnings](#2026-12-02--session-learnings)
6. [2026-12-13 — macOS `uv` Setup & Troubleshooting](#2026-12-13--macos-uv-setup--troubleshooting)
7. [2026-12-25 — Core Concepts & Comparisons](#2026-12-25--core-concepts--comparisons)
8. [2026-12-26 — LangSmith Setup & Tracing](#2026-12-26--langsmith-setup--tracing)

---

## Course Documentation & References

### Architecture Overview

```mermaid
flowchart LR
    U["User Prompt"] --> MW1["Middleware\n(Before / Summarization)"]
    MW1 --> M["LLM\n(Gemini / Groq / OpenAI)"]
    M -->|"Tool Call?"| T["Tools\n(Web Search / Custom @tool)"]
    T -->|"ToolMessage"| M
    M -->|"Final Output"| SO["Structured Output\n(Pydantic / JSON Schema)"]
    SO --> MW2["Middleware\n(After / Checkpointer)"]
    MW2 --> R["Response"]
```

| Resource                     | Link                                      |
| ---------------------------- | ----------------------------------------- |
| **LangChain Build Overview** | https://docs.langchain.com/build-overview |

---

## Setup & Repositories

- **2026-12-02** — Cloned [`Agentic-RAG`](https://github.com/rjzeref/Agentic-RAG.git) into `./Agentic-RAG`.

---

## Python Environment Setup (`uv`)

```powershell
uv init
uv venv
.venv\Scripts\activate
uv add -r requirements.txt // We can use this Command to downlaod any Packages
```

---

## API Keys & Dashboards

> **Note:** Store these keys in your `.env` file and avoid committing `.env` to version control.

| Provider       | Key Name    | API Key                                                                                                                                                                | Dashboard Link                       |
| -------------- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| **Google API** | `langchain` | `AQ.Ab8RN6I6cO1fr8r-p4R0RThk0Ebr4G4r4xnKg3yFHjtK9EfjUg`                                                                                                                | https://aistudio.google.com/api-keys |
| **Groq API**   | `groq`      | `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`                                                                                                             | https://console.groq.com/keys        |
| **OpenAI API** | `openai`    | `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` | https://platform.openai.com/api-keys |

---

## 2026-12-02 — Session Learnings

### 1. Jupyter Kernel Setup for `uv` `.venv`
- Install `ipykernel` inside the project environment (package name is `ipykernel`, not `ipykernel_launcher`):

  ```powershell
  uv add ipykernel
  ```
- Register `.venv` as a named Jupyter kernel so it appears under **Jupyter Kernel...** in VS Code / IDE:

  ```powershell
  .venv\Scripts\python.exe -m ipykernel install --user --name=agentic-rag --display-name="Agentic-RAG (.venv)"
  ```

---

## 2026-12-13 — macOS `uv` Setup & Troubleshooting

### 1. Create, Install & Activate the Project Environment

Run these commands from the repository root on macOS (zsh):

```zsh
cd /Users/I578087/Desktop/SELF/Agentic-RAG
uv venv
uv sync
source .venv/bin/activate
```

- `uv venv` creates the project environment at `.venv/`.
- `uv sync` installs the project dependencies using `pyproject.toml` and `uv.lock`; it also creates `.venv` if needed.
- `source .venv/bin/activate` activates it in the current shell. The earlier `.venv\Scripts\activate` command is for Windows.
- For this existing project, use `uv sync` to install dependencies. `uv add -r requirements.txt` adds requirements to the project metadata and can update the lockfile.

Expected result: the environment is created, dependencies are installed, and the shell uses the project environment after activation.

### 2. Run Commands Without Activation

`uv run` uses the project environment automatically:

```zsh
uv run python --version
```

Expected output: the Python version installed in the project environment (Python 3.12 with this repository’s `.python-version`).

### 3. Fix Running Installation from `learnings/`

Observed errors when running `uv add -r requirements.txt` from the `learnings/` directory:

```text
warning: `VIRTUAL_ENV=.venv` does not match the project environment path `/Users/I578087/Desktop/SELF/Agentic-RAG/.venv` and will be ignored; use `--active` to target the active environment instead
error: File not found: requirements.txt
```

- **Environment warning:** the active environment differs from the repository’s `.venv`. Use the repository environment for this project. `--active` is only appropriate when intentionally targeting another active environment.
- **Missing file:** `requirements.txt` is in the repository root, so the relative path does not resolve from `learnings/`.

With an environment already active, recover using:

```zsh
deactivate
cd /Users/I578087/Desktop/SELF/Agentic-RAG
uv sync
source .venv/bin/activate
```

Skip `deactivate` if no environment is active.

Expected result: dependencies are installed in the repository’s `.venv`, and activation selects that environment. `uv sync` does not require a `requirements.txt` argument.

---

## 2026-12-25 — Core Concepts & Comparisons

### 1. AI Agent vs. Agentic AI vs. Agentic Workflow vs. RAG vs. Agentic RAG

| Aspect | AI Agent | RAG | Agentic Workflow | Agentic AI | Agentic RAG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Definition** | A system that perceives, reasons, and acts autonomously to achieve goals. | An LLM technique where external knowledge is retrieved (DBs, vector stores, search) to ground responses. | A predefined, structured sequence of steps (often with LLM nodes, tools, and conditional branches) orchestrated to complete a task. | AI systems that go beyond answering—able to plan, take actions, use tools, and execute multi-step workflows autonomously. | RAG combined with agentic reasoning, where an agent decides *when*, *what*, and *where* to retrieve, evaluates results, and retries if needed. |
| **Main Purpose** | Automate tasks and interact with the environment. | Improve accuracy and grounding of responses with external knowledge. | Execute repeatable, controllable multi-step processes with predictable routing. | Extend LLMs into goal-driven autonomous workers that chain reasoning and actions. | Deliver accurate, verified answers for complex queries using iterative retrieval. |
| **Core Components** | Perception → Reasoning → Action → Feedback loop. | Retriever + Generator (LLM). | Fixed/conditional graph of steps, LLM calls, tools, and state. | Planning, tool use, memory, reasoning, execution. | Agent + Multiple retrievers/tools + Grading/self-correction loop. |
| **Autonomy Level** | High — can act on its own. | Low — only augments a single response. | Medium — follows designed control flow and branches. | Very High — self-directs, breaks down goals, and adapts dynamically. | High — dynamically chooses retrieval strategy and refines queries. |
| **Example Use Case** | A personal assistant that schedules meetings, sends emails, and books flights. | A chatbot that fetches company policies from a document store before answering. | A CI/CD or approval pipeline that drafts, reviews, and publishes content step by step. | AutoGPT-like system that researches a market, writes a report, and emails it without step-by-step prompting. | A research agent that searches vector docs + web, checks relevance, rewrites poor queries, and synthesizes a cited answer. |
| **External Data Dependency** | Optional (can act with or without retrieval). | Essential — relies on retrieved knowledge for correctness. | Optional / step-dependent. | Often uses both retrieval (RAG) and tools/APIs to act. | Essential — actively orchestrates retrieval across sources. |
| **Analogy** | A worker who can think and act. | A student checking notes before answering. | A well-defined assembly line with decision gates. | A project manager who plans, delegates, and executes tasks end-to-end. | A detective deciding which files to pull, verifying clues, and searching again if something is missing. |

> **In short:**
> - **RAG** = improves what the model *knows*.
> - **AI Agent** = makes the model *do things*.
> - **Agentic Workflow** = predefined, structured steps with LLM/tool decision gates.
> - **Agentic AI** = combines planning, reasoning, memory, and tools with autonomous execution.
> - **Agentic RAG** = gives RAG an agentic loop (decide, retrieve, evaluate, retry).

### 2. LangChain vs. LangGraph

| Aspect | LangChain | LangGraph |
| :--- | :--- | :--- |
| **Definition** | A framework for building applications powered by LLMs using “chains” and “agents.” | A framework (by the LangChain team) for building stateful, multi-actor workflows for AI agents. |
| **Focus** | Orchestration of prompts, tools, memory, and LLMs in a modular way. | Managing complex workflows as graphs with multiple steps, branches, and long-running state. |
| **Core Abstraction** | **Chain** → sequence of calls (LLM, tools, retrievers). **Agent** → dynamic decision-maker using tools. | **Graph** → nodes = functions/actors, edges = transitions. Enables state machines for agents. |
| **State Handling** | Mostly stateless (though it has memory modules). Each run is usually independent. | Stateful — built to persist agent state across multiple steps and interactions. |
| **Concurrency** | Limited (sequential flow is common). | Built for multi-actor and concurrent execution, like workflows with parallel branches. |
| **Best For** | Rapid prototyping of LLM apps (chatbots, RAG pipelines, single-agent systems). | Building production-grade, multi-step, multi-agent workflows (collaboration, long-term tasks). |
| **Example Use Case** | Customer support chatbot, document Q&A with RAG, simple agent with tool use. | Multi-agent research assistant, complex business process automation, persistent task manager with retries & recovery. |
| **Analogy** | A toolbox for building AI-powered apps. | A workflow engine for running and coordinating AI agents. |

> **In short:**
> - **LangChain** = great for quickly wiring LLMs, prompts, tools, and memory into useful applications.
> - **LangGraph** = great for scalable, reliable, stateful workflows where agents need to persist, retry, collaborate, or branch.

### 3. Flywheel Agent & Compound Engineering

| Concept | Definition | How It Works | Example / Goal |
| :--- | :--- | :--- | :--- |
| **Flywheel Agent** | An agentic system with a continuous feedback loop that gets better with every run. | User interactions, tool outputs, errors, and human feedback are captured → evaluated → fed back to improve prompts, retrieval, tools, or training data. | Each failure caught by HITL or evals becomes a test case or guideline, reducing future mistakes. |
| **Compound Engineering** | Building AI systems by combining multiple specialized components (rather than one monolithic LLM prompt). | Orchestrates LLMs + retrievers + tools + routers + guardrails + evaluators + memory so each improvement compounds system reliability. | An Agentic RAG app using a router, vector DB, web search, Pydantic validator, and evaluator together. |

> **In short:**
> - **Flywheel Agent** = *continuous improvement* through feedback and evaluation loops.
> - **Compound Engineering** = *system-level design* where multiple small, reliable components work together to outperform a single LLM call.

---

## 2026-12-26 — LangSmith Setup & Tracing

**LangSmith** is the observability, debugging, testing, and evaluation platform built by the LangChain team (works with LangChain, LangGraph, or any LLM app).

### 1. What It Provides
- **Tracing:** Step-by-step execution tree (`LangGraph` → `chatbot` → `ChatGroq` → `tools` → `chatbot`) with exact inputs and outputs.
- **Debugging:** Quickly spot why an agent called the wrong tool, looped, or hallucinated.
- **Latency, Tokens & Cost:** Per-call duration, token counts, and estimated cost.
- **Evaluation & Monitoring:** Run datasets/evals and track errors in production.

### 2. Environment Variables (`.env`)

No code changes are required for LangChain/LangGraph—just add these variables to the root `.env` file and restart the notebook kernel (never commit or log actual secret values):

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your-langsmith-api-key>
LANGSMITH_PROJECT=Agentic-RAG
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
```

### 3. Troubleshooting: Project Not Showing Up
- **Observed UI message:** `No agents available.` on `https://aws.smith.langchain.com` under **Tracing**.
- **Cause:** This account uses the AWS-hosted LangSmith region (`aws.smith.langchain.com`), so the default `api.smith.langchain.com` endpoint does not deliver traces to that dashboard.
- **Fix:** Add `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com` to `.env`, restart the notebook kernel, re-run `load_dotenv()`, and invoke any model/graph cell. Then open **Tracing** → **`Agentic-RAG`**.

### 4. Observed Tracing Dashboard (`Agentic-RAG`)

![LangSmith Tracing Dashboard](images/langsmith-tracing-dashboard.png)

*Observed 14 live traces captured across `ChatGroq`, `web_search` / `tavily_search`, and `LangGraph` runs (including latency, token counts, cost, and HITL `Command(resume=...)` executions).*

### 5. `uv` Workspace Troubleshooting (`learnings` Missing `pyproject.toml`)

- **Observed error** (Windows PowerShell, `C:\Users\Roumo\Desktop\learnings\Agentic-RAG`):

  ```text
  error: Workspace member `C:\Users\Roumo\Desktop\learnings\Agentic-RAG\learnings` is missing a `pyproject.toml` (matches: `learnings`)
  ```

- **Cause:** `pyproject.toml` had a `[tool.uv.workspace]` entry listing `members = ["learnings"]`, even though `learnings/` is a Markdown notes folder rather than a Python package.
- **Fix:** Remove the `[tool.uv.workspace]` block from `pyproject.toml`, then re-run `uv add -r requirements.txt`.
