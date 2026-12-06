# Agentic RAG — Course Study Notes

A structured reference log of concepts, setup commands, documentation, and resources from the course.

---

## Table of Contents
1. [Course Documentation & References](#course-documentation--references)
2. [Setup & Repositories](#setup--repositories)
3. [Python Environment Setup (`uv`)](#python-environment-setup-uv)
4. [API Keys & Dashboards](#api-keys--dashboards)
5. [2026-12-02 — Session Learnings](#2026-12-02--session-learnings)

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

### 2. Environment Variables & `load_dotenv()`
- You can name variables anything you want in `.env` **if** you pass them explicitly in code (`api_key=os.getenv("MY_KEY")`).
- When omitting `api_key` in `create_agent(...)`, the underlying SDK automatically looks for standard names in `os.environ` (e.g., `OPENAI_API_KEY`, `GROQ_API_KEY`, `GOOGLE_API_KEY`):

  ```python
  import os
  from dotenv import load_dotenv

  load_dotenv()
  os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
  ```

### 3. Creating & Invoking a LangChain Agent
- Basic agent setup and invocation in `1-langchain_intro.ipynb`:

  ```python
  from langchain.agents import create_agent

  agent = create_agent(
      model="groq:openai/gpt-oss-120b",
      tools=[],
      system_prompt="You are an excellent data analyst",
  )

  agent.invoke(
      {
          "messages": [
              {
                  "role": "user",
                  "content": "Whats the Weather in New York",
              }
          ]
      }
  )
  ```

### 4. Troubleshooting Notes
- **OpenAI `429 RateLimitError` (No credits remaining)**: Add billing credits on OpenAI, or switch `model=` to another installed provider such as Groq (`"groq:openai/gpt-oss-120b"`) or Google Gemini (`"google_genai:gemini-2.5-flash"`).
- **Groq `404 model_not_found`**: Verify the exact model ID available on your Groq account (e.g., `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`).
- **Git hygiene**: Added `.gitignore` to exclude `.env`, `.venv/`, `__pycache__/`, and `.ipynb_checkpoints/`.

---

## 2026-12-03 — Session Learnings

### 1. Model Integrations (`2-model_integration.ipynb`)
- **Loading API keys** for multiple providers from `.env`:

  ```python
  import os
  from dotenv import load_dotenv

  load_dotenv()

  os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
  os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
  os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
  ```
- **Unified initialization (`init_chat_model`)** — use `provider:model` prefix (e.g., `google_genai:`); without a prefix it defaults to OpenAI:

  ```python
  from langchain.chat_models import init_chat_model

  model1 = init_chat_model("gpt-4.1")
  model2 = init_chat_model("google_genai:gemini-3.5-flash-lite")

  response = model2.invoke("Hi How are you ?")
  response.content[0]["text"]
  ```
- **Provider-specific classes** (`ChatOpenAI`, `ChatGoogleGenerativeAI`, `ChatGroq`):

  ```python
  from langchain_google_genai import ChatGoogleGenerativeAI
  model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

  from langchain_groq import ChatGroq
  model = ChatGroq(model="openai/gpt-oss-20b")
  ```
  *(Note: `gemini-2.5-flash-lite` is deprecated for new users—use `gemini-3.5-flash-lite`. `ChatOpenAI` only calls OpenAI.)*

- **Inspecting model capabilities (`model.profile`):** Check supported inputs/outputs, token limits, tool calling, structured output, and reasoning support:

  ```python
  model.profile
  {
       'name': 'Gemini 3.5 Flash Lite',
       'release_date': '2026-07-21',
       'last_updated': '2026-07-21',
       'open_weights': False,
       'max_input_tokens': 1048576,
       'max_output_tokens': 65536,
       'text_inputs': True,
       'image_inputs': True,
       'audio_inputs': True,
       'pdf_inputs': True,
       'video_inputs': True,
       'text_outputs': True,
       'image_outputs': False,
       'audio_outputs': False,
       'video_outputs': False,
       'reasoning_output': True,
       'tool_calling': True,
       'structured_output': True,
       'attachment': True,
       'temperature': True,
       'image_url_inputs': True,
       'image_tool_message': True,
       'tool_choice': True,
       'reasoning_effort_levels': ['minimal', 'low', 'medium', 'high'],
       'reasoning_effort_default': 'minimal',
  }
  ```

### 2. Streaming (`.stream()`)
- Streams `AIMessageChunk` objects in real time so you can process each chunk as it arrives:

  ```python
  user_prompt = "Generate me a 25 Word Content for Spider Man"

  for chunk in model.stream(user_prompt):
      print(chunk.text, end="!", flush=True)
  ```

### 3. Batching & Shared System Prompt (`.batch()`)
- Use `ChatPromptTemplate` to define a single system prompt once, pipe it to the model (`system_prompt | model`), and run multiple inputs concurrently with `max_concurrency` and `max_tokens`:

  ```python
  from langchain_core.prompts import ChatPromptTemplate

  system_prompt = ChatPromptTemplate.from_messages([
      ("system", "Give a concise 2-sentence Details Only."),
      ("human", "{input}"),
  ])

  chain_model = system_prompt | model

  user_prompt = [
      "Toby Macgure I need info",
      "Andrew garfield's age when he did Spider man",
      "Tom Holand's Latest spider man Movie is ??",
  ]

  responses = chain_model.batch(
      [{"input": q} for q in user_prompt],
      config={"max_concurrency": 3},
      max_tokens=150,
  )
  for res in responses:
      print(res.text)
      print("\n")
  ```

### 4. Tools (`3-tools_creation.ipynb`)
- **Tool anatomy:** A pairing of a **Schema** (name, description, JSON schema arguments from type hints) and an **Executable Function** (`def` sync vs `async def` coroutine).
- **Binding tools to a model (`bind_tools`):**

  ```python
  from langchain.tools import tool

  @tool
  def get_weather(location: str):
      """This will Return the Weather of the Given Location"""
      return f"Sunny in {location}"

  model_with_tools = model.bind_tools([get_weather])
  model_with_tools.invoke("Whats the weather in Prauge")
  ```
- **Important:** `model_with_tools.invoke(...)` only **requests** the tool call (`response.tool_calls`); it does **not** execute `get_weather`. Use `create_agent(model=..., tools=[get_weather])` for automatic execution, or call `get_weather.invoke(response.tool_calls[0]["args"])` manually.
- **Manual tool-calling loop** (Generate Tool Calls → Execute Tools → Final Response):

  ```mermaid
  flowchart LR
      M1["messages\n(HumanMessage)"] -->|"1. invoke()"| LLM1["model_with_tools"]
      LLM1 -->|"2. tool_calls"| T["get_weather.invoke(tool_call)"]
      T -->|"3. ToolMessage"| M2["messages\n(+ AIMessage + ToolMessage)"]
      M2 -->|"4. invoke()"| LLM2["model_with_tools"]
      LLM2 --> R["final_response.text"]
  ```

  ```python
  # 1. Generate Tool Calls
  messages = [{"role": "user", "content": "Whats the weather in Prauge"}]
  gen_msg = model_with_tools.invoke(messages)
  messages.append(gen_msg)

  # 2. Execute Tools to Collect Results
  for tool_call in gen_msg.tool_calls:
      result = get_weather.invoke(tool_call)
      messages.append(result)

  # 3. Send Tool Results Back for Final Answer
  final_response = model_with_tools.invoke(messages)
  final_response.text
  ```
  - `get_weather.invoke(tool_call)` returns a `ToolMessage` (matching `tool_call["id"]`) so the model knows which tool call each result belongs to when generating `final_response`.

---

## 2026-12-05 — Session Learnings

### 1. Messages (`4-messages.ipynb`)
- **What they are:** Messages are the fundamental unit of context for models in LangChain, representing both inputs and outputs. Every message contains **role**, **content**, and **metadata**.
- **Standard Message Types:** `SystemMessage` (`system`), `HumanMessage` (`user`), `AIMessage` (`assistant`), and `ToolMessage` (`tool`).
- **Text Prompt vs. Message Prompt:**
  - **Text Prompt:** A plain string (`model.invoke("...")`)—LangChain wraps it as a single `HumanMessage`.
  - **Message Prompt:** A list of messages for system instructions, multi-turn history, or tool results:

    ```python
    from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

    messages = [
        SystemMessage("You are a helpful weather assistant."),
        HumanMessage("What's the weather in Prague?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "get_weather", "args": {"location": "Prague"}, "id": "call_1"}],
        ),
        ToolMessage(content="Sunny in Prague", tool_call_id="call_1"),
    ]
    response = model.invoke(messages)
    ```
  - `ToolMessage` must follow an `AIMessage` with `tool_calls`, and its `tool_call_id` must match the `id` in `tool_calls`.

### 2. Structured Output (`5-structured_output.ipynb`)
- **Schema definition & binding** using Pydantic `BaseModel` and `with_structured_output`:

  ```python
  from pydantic import BaseModel, Field

  class Movie(BaseModel):
      title: str = Field(description="Title of the Movie")
      year: int = Field(description="Release year")
      rating: float = Field(description="IMDb-style rating out of 10")

  model_with_structure = model.with_structured_output(Movie, method="json_mode")
  model_with_structure.invoke("Give me info about Spider-Man: Brand New Day in JSON with keys: title, year, rating")
  ```
- **Important Gotchas & Error Outputs:**
  1. **Groq `400 tool_use_failed`:** Default `with_structured_output(Movie)` uses `tool_choice="required"`. Some Groq models (e.g., `openai/gpt-oss-20b`) may output plain Markdown instead of calling the tool. Fix by using `method="json_mode"` or switching to Gemini (`ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")`).
  2. **Groq `json_mode` requires `"json"` in the prompt:** Otherwise Groq returns `400: 'messages' must contain the word 'json' in some form`.
  3. **`OutputParserException` with `json_mode`:** `json_mode` only guarantees *valid JSON*, not your exact Pydantic field names—explicitly list the required keys (`title, year, rating`) in the prompt, or use Gemini which enforces the Pydantic schema natively.
- **Using Google Gemini (Recommended for Native Schema Enforcement):**
  Unlike Groq's `json_mode`, `ChatGoogleGenerativeAI` natively enforces your exact Pydantic schema (`Movie`) out of the box—no `method="json_mode"`, no `"json"` keyword needed in the prompt, and no missing-field `OutputParserException`:

  ```python
  from langchain_google_genai import ChatGoogleGenerativeAI
  from pydantic import BaseModel, Field

  class Movie(BaseModel):
      title: str = Field(description="Title of the Movie")
      year: int = Field(description="Release year")
      rating: float = Field(description="IMDb-style rating out of 10")

  gemini_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
  structured_gemini = gemini_model.with_structured_output(Movie)
  structured_gemini.invoke("Spider Man Brand New Day re-release")
  ```
- **Combining `create_agent` + Web Search + Nested JSON Schema (`5-structured_output.ipynb`):**
  - **Why:** Without live search and `"null"` types, models hallucinate missing/recent facts (e.g., guessing `2023`/`2024` instead of `07/05/2026`). Pairing `create_agent(..., response_format=json_schema)` with a web search tool grounds the output in real data and returns `None` (`null`) for unverified fields.

  ```mermaid
  flowchart LR
      U["User Query"] --> A["create_agent\n(Gemini 3.5 Flash Lite)"]
      A -->|"1. Search"| W["web_search\n(DuckDuckGo / Bing)"]
      W -->|"2. Live Results"| A
      A -->|"3. Validate"| S["JSON Schema\n(allows null)"]
      S --> O["structured_response\n(Verified + None for missing)"]
  ```
  - **Key JSON Schema & `ddgs` gotchas:**
    - JSON Schema has no `"date"` type—use `"type": ["string", "null"]` with a format description.
    - Every key in `"required"` must exist in `"properties"`.
    - Wrap `DuckDuckGoSearchAPIWrapper(backend="bing", max_results=3)` in a `@tool` with `try/except` so empty/rate-limited queries don't crash the agent.


  ```python
  from langchain.agents import create_agent
  from langchain.tools import tool
  from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

  wrapper = DuckDuckGoSearchAPIWrapper(backend="bing", max_results=3)

  json_schema = {
      "title": "Movie",
      "description": "Details about a movie",
      "type": "object",
      "properties": {
          "title": {"type": "string", "description": "Title of the movie"},
          "date": {
              "type": ["string", "null"],
              "description": "Release date in day/month/year format, or null if not found",
          },
          "rating": {
              "type": ["number", "null"],
              "description": "IMDb-style rating out of 10, or null if not found",
          },
          "genre": {
              "type": ["string", "null"],
              "description": "Movie genre(s), or null if not found",
          },
          "budget": {
              "type": ["string", "null"],
              "description": "Production budget estimate in Rupees, or null if not found",
          },
          "cast": {
              "type": ["array", "null"],
              "description": "List of cast members and their characters",
              "items": {
                  "type": "object",
                  "properties": {
                      "actor": {"type": "string", "description": "Actor / cast member name"},
                      "character": {"type": "string", "description": "Character name played"},
                  },
                  "required": ["actor", "character"],
              },
          },
      },
      "required": ["title", "date", "rating", "genre", "budget", "cast"],
  }

  @tool
  def web_search(query: str) -> str:
      """Search the web for up-to-date information."""
      try:
          return wrapper.run(query)
      except Exception as e:
          return f"Search failed: {e}"

  agent = create_agent(
      model="google_genai:gemini-3.5-flash-lite",
      tools=[web_search],
      system_prompt=(
          "Do at most 1 web search, then answer using the Movie schema. "
          "And Bring me the Exact Data, if you didn't get it say - 'null'"
      ),
      response_format=json_schema,
  )

  result = agent.invoke(
      {"messages": [{"role": "user", "content": "Could you plese give info on Krishnavataram Part 1: The Heart (Hridayam)"}]}
  )
  result["structured_response"]
  ```
  **Verified Output:**

    ```python
    {
        'title': 'Krishnavataram Part 1: The Heart (Hridayam)',
        'date': '07/05/2026',
        'rating': None,
        'genre': 'Devotional / Epic',
        'budget': None,
        'cast': [
            {'actor': 'Siddharth Gupta', 'character': 'Krishna'},
            {'actor': 'Sushmitha Bhat', 'character': 'Radha'},
            {'actor': 'Sanskruti Jayana', 'character': 'Satyabhama'},
            {'actor': 'Nivaashiyni Krishnan', 'character': 'Rukmini'},
        ],
    }
    ```

### 3. Structured Output Schema Types Comparison (`2026-12-06`)

  | Feature                | Pydantic `BaseModel`         | `TypedDict`                      | `dataclass`                       | JSON Schema (`dict`)            |
  | :--------------------- | :--------------------------- | :------------------------------- | :-------------------------------- | :------------------------------ |
  | **Return type**        | Pydantic object              | `dict`                           | Dataclass object                  | `dict`                          |
  | **Access style**       | `res.title`                  | `res["title"]`                   | `res.title`                       | `res["title"]`                  |
  | **Runtime validation** | **Yes**                      | No                               | No                                | Schema-enforced by model        |
  | **Field descriptions** | `Field(description=...)`     | `Annotated[..., "..."]`          | `field(metadata=...)` / docstring | `"description": "..."`          |
  | **Nested structures**  | Nested `BaseModel`           | Nested `TypedDict`               | Nested `dataclass`                | Nested `"object"` / `"array"`   |
  | **Best for**           | Production apps & validation | LangGraph `State` & simple dicts | Lightweight Python objects        | Dynamic / external JSON schemas |

---

## 2026-12-06 — Middleware (`6-middleware.ipynb`)

**Middleware** is an interceptor layer that wraps around an agent's execution loop (`create_agent(..., middleware=[...])`). It lets you inspect, modify, or control what happens **before and after** model calls or tool calls without changing your core agent logic.

### Common Use Cases
- **Human-in-the-Loop (HITL):** Pause before sensitive tool calls (e.g., deleting data, sending emails) for user approval.
- **Context & History Management:** Automatically summarize or trim long message histories before hitting token limits.
- **Guardrails & PII Redaction:** Mask sensitive data or block unsafe inputs/outputs.
- **Retries & Fallbacks:** Retry failed calls or switch to a backup model on rate limits.
- **Logging & Observability:** Track token usage, latency, and tool executions at every step.

### Middleware Categories

  | Middleware Category       | Examples                                                                                                                 | Description                                                                                                            |
  | :------------------------ | :----------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
  | **Control & Limits**      | `HumanInTheLoopMiddleware`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`                                        | Pause for human approval on sensitive actions, or cap max model/tool calls to prevent infinite loops.                  |
  | **Reliability & Routing** | `ModelRetryMiddleware`, `ToolRetryMiddleware`, `ModelFallbackMiddleware`, `ModelRouterMiddleware`, `ToolErrorMiddleware` | Automatically retry failed calls, fall back to backup models, route between models, and handle tool errors gracefully. |
  | **Context & Memory**      | `SummarizationMiddleware`, `ContextEditingMiddleware`, `TodoListMiddleware`                                              | Summarize or trim long conversation histories to stay within token limits and manage task state.                       |
  | **Safety & Guardrails**   | `PIIMiddleware`, `ModelRefusalMiddleware`                                                                                | Detect/redact sensitive PII (emails, keys) and handle model refusals or policy guardrails.                             |
  | **Tooling & Execution**   | `LLMToolSelectorMiddleware`, `LLMToolEmulator`, `ShellToolMiddleware`, `FilesystemFileSearchMiddleware`                  | Dynamically select relevant tools, emulate tools during testing, or provide shell/file-search capabilities.            |
  | **Custom Hooks**          | `@before_model`, `@after_model`, `@wrap_model_call`, `@wrap_tool_call`, `@dynamic_prompt`                                | Write custom Python logic to inspect, modify, or wrap agent, model, and tool execution.                                |

```python
from langchain.agents import create_agent

agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[...],
    middleware=[...],
)
```

### Message-Based Summarization (`SummarizationMiddleware`)
- Automatically summarizes older messages once a threshold (`trigger`) is reached while keeping the most recent messages (`keep`).
- **Key imports & gotchas:**
  - `InMemorySaver` is imported from `langgraph.checkpoint.memory` (not `langchain.checkpoint.memory`).
  - `trigger` and `keep` are keyword arguments **inside** `SummarizationMiddleware(...)`.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model=model,
            trigger=("messages", 10),
            keep=("messages", 4),
        )
    ],
)
```

- **Testing `thread_id` & Watching Summarization Trigger:**

  ```python
  # Run with Thread ID to Give Context of the Specific User
  config = {"configurable": {"thread_id": "test-1"}}

  questions = [
      "What is 7+8.5",
      "What is Thermodynamics",
      "How do we correctly Remove Splinter from hand In Detail ",
  ]

  for q in questions:
      response = agent.invoke({"messages": [HumanMessage(content=q)]}, config)
      print(f"Messages: {len(response['messages'])}")
  ```

- **Observed Behavior:**
  - Before hitting the `10`-message threshold, `len(response['messages'])` grows (`8` → `10`).
  - Once `trigger=("messages", 10)` is reached, `SummarizationMiddleware` compresses older messages into a single `HumanMessage` (`additional_kwargs={'lc_source': 'summarization'}`) and keeps the recent `4` messages (`keep=("messages", 4)`), dropping the total count down to `6`.

- **Sample Output (when summarization triggers):**

  ```text
  Messages: 8
  Messages: 10
  Messages: 6
  ```

  ```python
  # Sample response["messages"] after summarization triggers (6 messages total):
  [
      HumanMessage(
          content=(
              "Here is a summary of the conversation to date:\n\n"
              "## SESSION INTENT\n"
              "The user is asking a series of miscellaneous questions...\n\n"
              "## SUMMARY\n"
              "- Calculated 7 + 8.5 = 15.5.\n"
              "- Calculated 67 / 98 ≈ 0.6837...\n\n"
              "## ARTIFACTS\nNone\n\n"
              "## NEXT STEPS\n- Answer the user's repeated question..."
          ),
          additional_kwargs={"lc_source": "summarization"},
      ),
      AIMessage(content=[{"type": "text", "text": "7 + 8.5 = 15.5", ...}]),
      HumanMessage(content="What is Thermodynamics"),
      AIMessage(content=[{"type": "text", "text": "**Thermodynamics** is a branch of physics...", ...}]),
      HumanMessage(content="How do we correctly Remove Splinter from hand In Detail "),
      AIMessage(content=[{"type": "text", "text": "Removing a splinter safely...", ...}]),
  ]
  ```

- **Summarization Middleware Flow:**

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

### Human-in-the-Loop Middleware (`HumanInTheLoopMiddleware`)
- **What it is:** Pauses an agent's execution right before specified tools run, saves state via a checkpointer (`InMemorySaver` + `thread_id`), and waits for a human to **approve**, **edit**, or **reject** the tool call before resuming.
- **Where it is used:** Irreversible database writes/deletes, sending emails/messages, financial/API side effects, and shell/file operations.

  ```mermaid
  sequenceDiagram
      participant U as User (thread_id)
      participant A as Agent + Checkpointer
      participant H as HumanInTheLoopMiddleware
      participant T as Tool (send_mail)

      U->>A: agent.invoke(prompt, config)
      A->>H: Intercepts send_mail call
      H-->>U: Pause & wait for decision
      U->>A: Command(resume={"decisions": [{"type": "approve" | "edit" | "reject"}]})
      A->>T: Execute tool (if approved/edited)
      T-->>U: Final Response
  ```

- **Setup (`read_mail` & `send_mail`):**

  ```python
  from langchain.agents import create_agent
  from langchain.agents.middleware import HumanInTheLoopMiddleware
  from langgraph.checkpoint.memory import InMemorySaver


  def read_mail(email_id: str):
      """Mock Function to Read an Email by its ID"""
      return f"Email content for ID {email_id}"


  def send_mail(recipient: str, subject: str, body: str):
      """Mock function to Send an Email"""
      return f"Email sent to {recipient} with Subject - '{subject}'"


  agent = create_agent(
      model=model,
      tools=[read_mail, send_mail],
      checkpointer=InMemorySaver(),
      middleware=[
          HumanInTheLoopMiddleware(
              interrupt_on={
                  "send_mail": {
                      "allowed_decisions": ["approve", "edit", "reject"],
                  },
                  "read_mail": False,
              }
          ),
      ],
  )
  ```

- **Resuming with `approve` or `edit` (`Command`):**

  ```python
  from langgraph.types import Command

  # Approve
  agent.invoke(
      Command(resume={"decisions": [{"type": "approve"}]}),
      config=config,
  )

  # Edit arguments before execution
  agent.invoke(
      Command(
          resume={
              "decisions": [
                  {
                      "type": "edit",
                      "edited_action": {
                          "name": "send_mail",
                          "args": {
                              "recipient": "new_email@example.com",
                              "subject": "Updated Subject",
                              "body": "Updated body text",
                          },
                      },
                  }
              ]
          }
      ),
      config=config,
  )
  ```

- **Sample Output (Interrupt → Resume):**

  ```python
  # 1. Before approval (pauses with __interrupt__):
  {
      "__interrupt__": [
          Interrupt(
              value={
                  "action_requests": [
                      {
                          "name": "send_mail",
                          "args": {
                              "recipient": "user@example.com",
                              "subject": "Hello",
                              "body": "...",
                          },
                      }
                  ],
                  "review_configs": [
                      {
                          "action_name": "send_mail",
                          "allowed_decisions": ["approve", "edit", "reject"],
                      }
                  ],
              }
          )
      ]
  }

  # 2. After Command(resume={"decisions": [{"type": "approve"}]}):
  # ToolMessage: "Email sent to user@example.com with Subject - 'Hello'"
  # AIMessage:   "I have sent the email to user@example.com."
  ```
