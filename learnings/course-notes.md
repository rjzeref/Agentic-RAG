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

| Resource | Link |
| --- | --- |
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

| Provider | Key Name | API Key | Dashboard Link |
| --- | --- | --- | --- |
| **Google API** | `langchain` | `AQ.Ab8RN6I6cO1fr8r-p4R0RThk0Ebr4G4r4xnKg3yFHjtK9EfjUg` | https://aistudio.google.com/api-keys |
| **Groq API** | `groq` | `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` | https://console.groq.com/keys |
| **OpenAI API** | `openai` | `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` | https://platform.openai.com/api-keys |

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
