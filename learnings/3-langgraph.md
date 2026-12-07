# Agentic RAG — LangGraph Notes

A structured reference of LangGraph concepts, state graphs, nodes, edges, persistence, diagrams, and outputs.

---

## Table of Contents
1. [2026-12-08 — Graph API & Basic Chatbot (`1-Basic_Chatbot.ipynb`)](#2026-12-08--graph-api--basic-chatbot-1-basic_chatbotipynb)
2. [LangGraph Functional API (`@entrypoint` & `@task`)](#langgraph--functional-api-entrypoint--task)

---

## 2026-12-08 — Graph API & Basic Chatbot (`1-Basic_Chatbot.ipynb`)

> **Setup Note:** In `requirements.txt`, the package name is `langgraph` (with two `g`s, not `langraph`).

### 1. Core Building Blocks
- **State:** A shared data structure (`TypedDict` or Pydantic `BaseModel`) representing the current snapshot of the graph.
  - `messages` has type `list`. The `add_messages` reducer in `Annotated` appends new messages to the existing list rather than overwriting it.
- **Nodes:** Python functions (like `llmchatbot`) that read `State`, call an LLM or tool, and return `State` updates.
- **Edges:** Connections that define which node runs next:
  - **Normal Edges:** Always route from Node A → Node B (`START` → `chatbot` → `END`).
  - **Conditional Edges:** Dynamically route based on `State` (e.g., if `tool_calls` exist, go to `tools`; otherwise go to `END`).

### 2. Visual Flow (`StateGraph` + `State`)

```mermaid
flowchart TD
    S(["START"]) -->|"Initial State"| N1["chatbot\n(Calls LLM)"]
    N1 -->|"No tool_calls"| E(["END\n(Final State)"])
    N1 -.->|"Has tool_calls"| N2["tools\n(Runs Tool)"]
    N2 -->|"Updated State"| N1
```

### 3. Basic `StateGraph` Implementation

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


class State(TypedDict):
    """Shared graph state.

    `messages` has type `list`. The `add_messages` reducer in `Annotated`
    defines how this key is updated—appending new messages to the existing
    list rather than overwriting it.
    """

    messages: Annotated[list, add_messages]


def llmchatbot(state: State):
    """Node that reads conversation history, invokes the LLM, and appends the reply."""
    return {"messages": [llm.invoke(state["messages"])]}


graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", llmchatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

graph = graph_builder.compile()
```

---

## LangGraph — Functional API (`@entrypoint` & `@task`)

The **Functional API** lets you build stateful, persistent workflows using **standard Python control flow** (`if`, `for`, `while`) instead of explicitly wiring `StateGraph` nodes and edges.

- **`@entrypoint(checkpointer=...)`:** Marks the main workflow function and enables persistence, streaming, and human-in-the-loop.
- **`@task`:** Wraps individual units of work (e.g., an LLM or tool call) so their results are checkpointed and can run concurrently (`.result()`).

```python
from langgraph.func import entrypoint, task
from langgraph.checkpoint.memory import InMemorySaver


@task
def call_llm(prompt: str) -> str:
    return model.invoke(prompt).text


@entrypoint(checkpointer=InMemorySaver())
def workflow(user_input: str) -> str:
    result = call_llm(user_input).result()
    return result


workflow.invoke(
    "Explain LangGraph in one sentence.",
    config={"configurable": {"thread_id": "1"}},
)
```

### Graph API vs. Functional API

  | Feature | Graph API (`StateGraph`) | Functional API (`@entrypoint` / `@task`) |
  | :--- | :--- | :--- |
  | **Structure** | Explicit nodes, edges, and shared `State` | Standard Python functions (`if` / `for` / `while`) |
  | **Best for** | Complex multi-agent routing & visual graphs | Linear or Python-native workflows |
