# Agentic RAG — LangGraph Notes

A structured reference of LangGraph concepts, state graphs, nodes, edges, persistence, diagrams, and outputs.

---

## Table of Contents
1. [2026-12-08 — Graph API & Basic Chatbot (`1-Basic_Chatbot.ipynb`)](#2026-12-08--graph-api--basic-chatbot-1-basic_chatbotipynb)
2. [LangGraph Functional API (`@entrypoint` & `@task`)](#langgraph--functional-api-entrypoint--task)
3. [2026-12-13 — Tools, ReAct Agent, Memory & Streaming](#2026-12-13--tools-react-agent-memory--streaming)
4. [2026-12-25 — Human-in-the-Loop (HITL) (`Basic_Chatbot.ipynb`)](#2026-12-25--human-in-the-loop-hitl-basic_chatbotipynb)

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

---

## 2026-12-13 — Tools, ReAct Agent, Memory & Streaming

All code below comes from `src/agentic_rag/langgraph/1-Basic_Chatbot.ipynb`. API keys (`GROQ_API_KEY`, `TAVILY_API_KEY`) are read from the root `.env` file.

### 1. Chatbot with a Web Search Tool

Model: Groq `openai/gpt-oss-20b`. Tool: Tavily search wrapped in a `@tool` function. `bind_tools` only lets the model *request* a tool call; the graph's `ToolNode` runs it.

```python
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain.tools import tool

model = ChatGroq(model="openai/gpt-oss-20b")
tavily_search = TavilySearch(max_results=2)

@tool
def web_search(query: str) -> dict:
    """Search the web for current information about people, places, or topics."""
    return tavily_search.invoke({"query": query})

tools = [web_search]
model_with_tools = model.bind_tools(tools)
```

Output from the notebook run of `model.invoke("Hello How u doin ??").content`:

```text
Hey there! I'm doing great—thanks for asking. How about you? What's on your mind today?
```

`web_search.invoke(...)` returns a dict with the keys `query`, `follow_up_questions`, `answer`, `images` and `results`. Each item in `results` has `url`, `title`, `content` and `score`.

### 2. `ToolNode` + `tools_condition`

| Component | Role |
| :--- | :--- |
| `ToolNode(tools)` | Prebuilt node that executes the tool calls found in the last `AIMessage` and returns `ToolMessage`s. |
| `tools_condition` | Prebuilt routing function. It goes to `"tools"` if the last message has `tool_calls`, otherwise to `END`. |
| `add_edge("tools", "llmchatbot")` | Sends the tool result back to the model so it can write the final answer. |

```python
from langgraph.prebuilt import ToolNode, tools_condition

def chatbot(state: State):
    return {"messages": [model_with_tools.invoke(state["messages"])]}

graph_builder = StateGraph(State)

graph_builder.add_node("llmchatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "llmchatbot")
# Run tools when requested; otherwise finish the graph.
graph_builder.add_conditional_edges("llmchatbot", tools_condition)
graph_builder.add_edge("tools", "llmchatbot")

graph = graph_builder.compile()
```

Graph diagram from the notebook (cell output):

![Chatbot with tools graph](images/langgraph-chatbot-tools-graph.png)

Invoke and stream. The output below is from the notebook run:

```python
response = graph.invoke({"messages": [{"role": "user", "content": "Hi"}]})
response["messages"][-1].content
```

```text
'Hello! How can I help you today?'
```

```python
for event in graph.stream(
    {"messages": [{"role": "user", "content": "Hi How are you?"}]},
    stream_mode="updates",
):
    for value in event.values():
        print(value["messages"][-1].content)
```

```text
Hi there! I'm doing great—thanks for asking. How can I help you today?
```

- Asking *"Search the web: Who is ... Include source URLs in your answer."* makes the model call `web_search`, and the final answer includes the source URLs from the Tavily results.
- Without a checkpointer, every `invoke` starts a fresh conversation.

### 3. ReAct Agent (Reason + Act)

ReAct runs a loop: the model requests a tool (**Act**), the tool result comes back as a `ToolMessage` (**Observe**), and the model decides what to do next (**Reason**). In the graph, the `tools -> model` edge is what creates the loop.

| Stage | What happens | `2 × 2 × 2` example |
| :--- | :--- | :--- |
| Act | The model emits a tool call in an `AIMessage`. | `multiply(a=2, b=2)` |
| Observe | `ToolNode` returns a `ToolMessage`. | `4` |
| Reason | The model decides whether another call is needed. | Another `2` remains, so it calls `multiply(a=4, b=2)`. |
| Final answer | A plain `AIMessage` with no `tool_calls`. | `2 × 2 × 2 = 8` |

Add a second tool and rebind:

```python
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two Numbers"""
    return a * b

tools = [web_search, multiply]
llm_with_tool = model.bind_tools(tools)
```

Build the ReAct graph. A `SystemMessage` is prepended on every model call and is not stored in `State`.

```python
from langchain_core.messages import SystemMessage

system_message = SystemMessage(content=
"""
        You are an assistant that uses tools to answer questions.

            - Use web_search for factual questions.
            - Use multiply for every multiplication operation.
            - For chained multiplication, use the previous tool result as an input to the next multiply call.
            - Complete every part of the user's request before answering.
            - Base factual answers on the search results.
""")

def tool_calling_llm(state: State):
    response = llm_with_tool.invoke(
        [system_message, *state["messages"]]
    )
    return {"messages": [response]}

builder = StateGraph(State)

builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm", tools_condition)
builder.add_edge("tools", "tool_calling_llm")

graph = builder.compile()
```

Chained tool calls. The output is from the notebook run, with call IDs removed:

```python
messages = graph.invoke({"messages": "what is 2 multiply 2 multiply 2 ??"})
for m in messages['messages']:
    m.pretty_print()
```

```text
Human Message:  what is 2 multiply 2 multiply 2 ??
Ai Message:     Tool Calls: multiply (a=2, b=2)
Tool Message:   multiply -> 4
Ai Message:     Tool Calls: multiply (a=4, b=2)
Tool Message:   multiply -> 8
Ai Message:     2 × 2 × 2 = **8**
```

A mixed query, `"What is latveria and what is 2 multiply 2 multiply 2 ??"`, was handled in one run. The notebook trace shows these steps:

```text
Ai Message:     Tool Calls: web_search (query="Latveria")
Tool Message:   web_search -> {...Tavily results...}
Ai Message:     Tool Calls: multiply (a=2, b=2)
Tool Message:   multiply -> 4
Ai Message:     Tool Calls: multiply (a=4, b=2)
Tool Message:   multiply -> 8
Ai Message:     Latveria is a fictional country in Marvel Comics ... So, 2 × 2 × 2 = 8.
```

The system prompt's "Complete every part of the user's request" line is what pushes the agent to handle both parts.

#### ReAct graph diagram

![ReAct agent graph](images/langgraph-react-agent-graph.png)

Ending a notebook cell with the bare name `graph` renders the diagram automatically, with no `draw_mermaid_png()` call needed. That is how the ReAct graph was displayed.

| Part of the diagram | Meaning |
| :--- | :--- |
| `__start__` -> `tool_calling_llm` | Solid arrow: the normal edge `add_edge(START, "tool_calling_llm")`. |
| Dotted arrows out of `tool_calling_llm` | Conditional edges from `tools_condition`. One goes to `tools` (the model requested a tool), the other to `__end__` (no tool call). |
| `tools` -> `tool_calling_llm` | Solid arrow: the normal edge `add_edge("tools", "tool_calling_llm")`. This is the ReAct loop. |
| `__tools__ = web_search, multiply` | The tools registered inside `ToolNode(tools)`. |

**Solid = always taken. Dotted = chosen at runtime by a routing function.**

> **Note:** `pretty_print()` shows each message in the trace (human, tool calls, tool results, final answer). That is how you inspect the ReAct loop.

### 4. Memory with a Checkpointer

By default, the graph forgets everything after `invoke` returns. A **checkpointer** saves a snapshot of the state after each step, and a **`thread_id`** tells LangGraph which conversation to load and save.

| Checkpointer | Storage |
| :--- | :--- |
| `MemorySaver` / `InMemorySaver` | RAM only. Lost when the process or kernel restarts. |
| `SqliteSaver` | A database file that survives restarts. |
| `PostgresSaver` | PostgreSQL, for production use. |

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}  # 1 thread_id = 1 conversation (like 1 row in a spreadsheet)
```

- Use the same `thread_id` to continue a conversation, and a new one to start a separate conversation.
- When continuing a thread, pass **only the new message**. The checkpointer restores the earlier messages.

```python
messages = graph.invoke({"messages": "My Name is ROumo Kundu"}, config=config)
for m in messages['messages']:
    m.pretty_print()
```

```text
Human Message:  My Name is ROumo Kundu
Ai Message:     Nice to meet you, ROumo Kundu! How can I help you today?
```

```python
messages = graph.invoke({"messages": "What is My Name and Where do I work "}, config=config)
for m in messages['messages']:
    m.pretty_print()
```

```text
Human Message:  My Name is ROumo Kundu                                  <- restored from the checkpoint
Ai Message:     Nice to meet you, ROumo Kundu! How can I help you today?
Human Message:  What is My Name and Where do I work
Ai Message:     Tool Calls: web_search (query="ROumo Kundu")
Tool Message:   web_search -> {...Tavily results...}
...
```

The first turn is replayed from the saved state, which shows that memory works. The model then chose to call `web_search` for the "where do I work" part instead of answering from the conversation.

### 5. Delete Stored Memory

```python
print(config["configurable"]["thread_id"])

graph.checkpointer.delete_thread(
    config["configurable"]["thread_id"]
)

snapshot = graph.get_state(config)
print(snapshot.values)
```

```text
1
{}
```

`delete_thread` removes every checkpoint for that thread, so `get_state` returns empty values.

### 6. Streaming — `stream()` vs `astream()`

| Method | Iterator | Use it for |
| :--- | :--- | :--- |
| `stream()` | Synchronous (`for`) | Scripts, notebooks and simple apps. |
| `astream()` | Asynchronous (`async for`) | Async apps and handling concurrent requests. It does not make a single model response faster. |

The **method** decides how you consume events. The **mode** (`stream_mode=`) decides what each event contains.

| Mode | What it streams | Common use |
| :--- | :--- | :--- |
| `values` | The full state after each step. | Inspect the accumulated state. |
| `updates` | Only what each node returned. | Track node activity (used above). |
| `messages` | LLM output chunks with metadata. | Token-by-token display. |
| `custom` | Events emitted from your nodes or tools. | Progress updates. |
| `debug` | Detailed execution information. | Troubleshooting. |

You can pass a list of modes (for example `stream_mode=["updates", "messages"]`). Each event then arrives as a `(mode, data)` tuple.

### 7. Error Encountered — Streaming a Checkpointed Graph

Observed in the notebook. The graph was compiled with `checkpointer=memory`, and `stream` was called with no `config` and a plain string. The code was copied from the earlier LangChain `model.stream` example:

```python
user_prompt = "Generate me a 25 Word Content for Spider Man"

for chunk in graph.stream(user_prompt):
    print(chunk.text, end="!", flush=True)
```

```text
ValueError: Checkpointer requires one or more of the following 'configurable' keys: thread_id, checkpoint_ns, checkpoint_id
```

| Cause | Fix |
| :--- | :--- |
| A graph compiled with a checkpointer needs a `thread_id` on every call. | Pass `config=config`. |
| `graph.stream` expects a state dict such as `{"messages": [...]}`, not a plain string. By default (`stream_mode="values"`) it yields state dicts, which have no `.text`. | Pass `{"messages": [...]}` and read `chunk["messages"]`, or use `stream_mode="messages"`. |

Corrected version. This is **not** a notebook run, so no output is shown:

```python
for chunk, metadata in graph.stream(
    {"messages": [{"role": "user", "content": "Generate me a 25 Word Content for Spider Man"}]},
    config=config,
    stream_mode="messages",
):
    print(chunk.content, end="", flush=True)
```

---

## 2026-12-25 — Human-in-the-Loop (HITL) (`Basic_Chatbot.ipynb`)

**Human-in-the-Loop** lets a graph **pause execution** inside a node/tool using `interrupt(...)`, save state with a checkpointer (`MemorySaver` / `InMemorySaver` + `thread_id`), and **resume** from the exact same point using `Command(resume=...)`.

### 1. Visual Flow

```mermaid
flowchart TD
    S(["START"]) --> N1["chatbot\n(Calls LLM)"]
    N1 --> N2["human_assistance\n(interrupt)"]
    N2 -.->|"Pause"| H["Human Input\n(resume)"]
    H -.->|"Command(resume)"| N2
    N2 --> N1
```

### 2. Implementation (Cells 39–41 of `Basic_Chatbot.ipynb`)

```python
from langgraph.types import Command, interrupt
from langchain_core.tools import tool


class State(TypedDict):
    messages: Annotated[list, add_messages]


graph_builder = StateGraph(State)


@tool
def human_assistance(query: str) -> str:
    """Request assistance from a human expert.
    Call this whenever the user asks for human assistance or expert guidance."""
    human_response = interrupt({"query": query})
    return human_response["data"]


tool = TavilySearch(max_results=2)
tools = [tool, human_assistance]

model = model.bind_tools(tools)


def chatbot(state: State):
    message = model.invoke(state["messages"])
    return {"messages": [message]}


graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools=tools))
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")

graph = graph_builder.compile(checkpointer=memory)
```

Triggering the interrupt (Cell 40):

```python
input_1 = "I need some info and assistance on Spiderman 616 . Please call the human_assistance tool. "
config = {"configurable": {"thread_id": "5"}}

events = graph.stream(
    {"messages": input_1},
    config,
    stream_mode="values",
)

for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()
```

Observed pause output:

```text
================================ Human Message =================================

I need some info and assistance on Spiderman 616 . Please call the human_assistance tool.
================================== Ai Message ==================================
Tool Calls:
  human_assistance (fc_39889896-b248-4cec-83cb-143000da3f77)
 Call ID: fc_39889896-b248-4cec-83cb-143000da3f77
  Args:
    query: Spiderman 616 assistance
```

Resuming with `Command(resume=...)` (Cell 41):

```python
input_2 = (
    "Explain the diff btn Spidermans ",
    "Explain Jean Grey and MJ and Gewn Stacy relationship ",
)

human_response = Command(resume={"data": input_2})

events = graph.stream(
    human_response,
    config,
    stream_mode="values",
)

for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()
```

Observed resumed output (excerpt):

```text
================================== Ai Message ==================================

**Human-Assistance Summary**

Below is a concise overview that answers the two key points requested by the human-assistant tool:

## 1. Differences Between the Various Spider-Man Versions
...
```

### 3. Troubleshooting & Key Takeaways

| Issue / Error | Cause | Fix |
| :--- | :--- | :--- |
| `TypeError: 'TavilySearch' object is not callable` | Earlier cell assigned `tool = TavilySearch(...)`, shadowing the `@tool` decorator. | Rename the Tavily variable (e.g., `search_tool`) and re-import `from langchain_core.tools import tool`. |
| `NotImplementedError: Unsupported message type: <class 'method'>` | Passed Python's built-in `input` instead of `input_1` to `graph.stream({"messages": input}, ...)`. | Pass `input_1` (the string variable). |
| `Command(resume=...)` repeated the same `Ai Message` | The LLM answered directly or called `tavily_search` instead of `human_assistance`, so no `interrupt(...)` was active. | Use a clearer docstring and/or a `SystemMessage` inside `chatbot` telling the model when to call `human_assistance`, and test on a fresh `thread_id`. |
