# Agentic RAG — LangChain & LangGraph Course

A hands-on learning repository exploring **LangChain**, **LangGraph**, **Tool Calling**, **Structured Output**, and **Agent Middleware** using `uv` and Python 3.12.

---

## Architecture Overview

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

### Summarization Middleware Flow

```mermaid
sequenceDiagram
    participant U as User (thread_id)
    participant S as SummarizationMiddleware
    participant C as InMemorySaver
    participant M as LLM

    U->>C: Load thread history
    C-->>S: Messages (e.g. 10 messages)
    S->>M: Summarize older turns (keep last 4)
    M-->>S: Summary HumanMessage
    S->>M: Summary + recent 4 + new prompt
    M-->>U: Final Response (6 messages saved)
```

---

## Notebooks

| Notebook | Topic | Key Concepts |
| :--- | :--- | :--- |
| [`1-langchain_intro.ipynb`](src/agentic_rag/1-langchain_intro.ipynb) | **Intro to Agents** | `create_agent`, `.env` setup, basic `agent.invoke()` |
| [`2-model_integration.ipynb`](src/agentic_rag/2-model_integration.ipynb) | **Model Integration** | `init_chat_model`, `ChatGoogleGenerativeAI`, `ChatGroq`, `.stream()`, `.batch()`, `model.profile` |
| [`3-tools_creation.ipynb`](src/agentic_rag/3-tools_creation.ipynb) | **Tools** | `@tool`, sync vs. async, `bind_tools`, manual tool-calling loop |
| [`4-messages.ipynb`](src/agentic_rag/4-messages.ipynb) | **Messages** | `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`, Text vs. Message prompts |
| [`5-structured_output.ipynb`](src/agentic_rag/5-structured_output.ipynb) | **Structured Output** | Pydantic `BaseModel`, `TypedDict`, `dataclass`, JSON Schema, Web Search + `response_format` |
| [`6-middleware.ipynb`](src/agentic_rag/6-middleware.ipynb) | **Middleware** | `SummarizationMiddleware`, `InMemorySaver`, `thread_id` memory |

---

## Quickstart (`uv`)

```powershell
# 1. Create & activate virtual environment
uv venv
.venv\Scripts\activate

# 2. Install dependencies
uv add -r requirements.txt

# 3. Register Jupyter kernel (optional)
.venv\Scripts\python.exe -m ipykernel install --user --name=agentic-rag --display-name="Agentic-RAG (.venv)"
```

Add your API keys to `.env` (see `.gitignore`—never commit `.env`):
```env
GOOGLE_API_KEY=...
GROQ_API_KEY=...
OPENAI_API_KEY=...
```

---

## Study Notes
- Full session-by-session notes, gotchas, and code snippets are logged in [`learnings/course-notes.md`](learnings/course-notes.md).
- Reference docs: [LangChain Build Overview](https://docs.langchain.com/build-overview)

### Key Takeaways & Gotchas
- **Model Providers:** Use `provider:model` (e.g., `google_genai:gemini-3.5-flash-lite`, `groq:openai/gpt-oss-20b`) or provider-specific classes; `ChatOpenAI` only calls OpenAI.
- **Tool Calling:** `model.bind_tools([...]).invoke(...)` only *requests* a tool call—use `create_agent(...)` for automatic execution or run `tool.invoke(tool_call)` manually.
- **Structured Output:** Allow `"null"` (`None`) in JSON Schema for unverified fields so models don't hallucinate; pair with a web search tool for live facts.
- **Middleware:** Pass `trigger` and `keep` inside `SummarizationMiddleware(...)` with `InMemorySaver` from `langgraph.checkpoint.memory`.
