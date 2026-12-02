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
