# Agentic RAG — Course Study Notes

A structured reference log of concepts, setup commands, documentation, and resources from the course.

---

## Table of Contents
1. [Course Documentation & References](#course-documentation--references)
2. [Setup & Repositories](#setup--repositories)
3. [Python Environment Setup (`uv`)](#python-environment-setup-uv)
4. [API Keys & Dashboards](#api-keys--dashboards)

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
