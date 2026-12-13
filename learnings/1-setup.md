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
