# Agentic RAG — Model Context Protocol (MCP) Notes

A structured reference covering MCP architecture, servers, clients, host apps, transports, and LangGraph integration.

---

## Table of Contents
1. [What Is MCP?](#what-is-mcp)
2. [Architecture Overview](#architecture-overview)
3. [Core Components (Server, Client, Host App)](#core-components-server-client-host-app)
4. [What MCP Servers Expose](#what-mcp-servers-expose)
5. [Transports (`stdio` vs. HTTP)](#transports-stdio-vs-http)
6. [Using MCP with LangGraph (`load_mcp_tools`)](#using-mcp-with-langgraph-load_mcp_tools)
7. [Why MCP vs. Regular `@tool` vs. Skills](#why-mcp-vs-regular-tool-vs-skills)
8. [2026-12-26 — Working Multi-Server MCP Implementation](#2026-12-26--working-multi-server-mcp-implementation)

---

## What Is MCP?

**MCP (Model Context Protocol)** is an open standard that gives AI applications a **single, consistent way to connect to external tools, data sources, and prompts**—like a "USB-C port for AI."

Instead of writing custom integration code for every model/app + tool pair, you build an **MCP Server** once, and any **MCP Client** (Claude Desktop, Cursor, Antigravity, or a Python/LangGraph agent) can connect to it and use its capabilities.

---

## Architecture Overview

![MCP Architecture — Servers, Clients, and Apps](images/mcp-architecture.jpg)

---

## Core Components (Server, Client, Host App)

| Component | Role | Examples |
| :--- | :--- | :--- |
| **MCP Server** | Exposes **context, tools, and prompts** over the MCP protocol. Each server can host many tools. | A **Math** server (`add()`, `divide()`), a **Data** server (DB queries, file reads), GitHub, Slack, or Google Drive MCP servers. |
| **MCP Client** | Maintains a **1:1 connection** with a specific MCP server from inside the host app, translating requests and responses. | Claude Desktop app client, Python MCP client (`langchain-mcp-adapters`). |
| **Host App** | The user-facing AI application that embeds one or more MCP clients and orchestrates the LLM/agent loop. | Claude Desktop app, a **LangGraph Agent**, IDE assistants. |

> **Key idea:** One **Host App** can hold multiple **MCP Clients**, and each client maintains a **1:1 connection** to its own **MCP Server**.

---

## What MCP Servers Expose

1. **Tools** — Executable functions the LLM can call (e.g., `add(a, b)`, `divide(a, b)`, `run_sql(query)`).
2. **Resources** — Read-only data/context the app can attach (e.g., files, database schemas, documentation).
3. **Prompts** — Reusable prompt templates provided by the server for common workflows.

---

## Transports (`stdio` vs. HTTP)

| Transport | How It Connects | Best For |
| :--- | :--- | :--- |
| **`stdio`** | Launches the MCP server as a local subprocess and communicates over standard input/output. | Local tools and development on the same machine. |
| **`streamable-http` / `sse`** | Connects to a remote MCP server over HTTP(S). | Shared, deployed, or cloud-hosted MCP servers. |

---

## Using MCP with LangGraph (`load_mcp_tools`)

In Python with `langchain-mcp-adapters`, a LangGraph agent acts as the **Host App**, connects through a Python **MCP Client**, and converts server tools into LangChain-compatible tools using `load_mcp_tools`:

```python
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server_params = StdioServerParameters(
    command="python",
    args=["math_server.py"],
)

async with stdio_client(server_params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await load_mcp_tools(session)  # Converts MCP tools for LangGraph
        # Pass `tools` into your LangGraph agent / ToolNode
```

*(Sample/reference snippet — not yet executed in `mcp.ipynb`.)*

---

## Why MCP vs. Regular `@tool` vs. Skills

| Concept | What It Is | Problem It Solves | Analogy |
| :--- | :--- | :--- | :--- |
| **Regular `@tool`** | A Python function defined **inside one app/repo**. | Quick custom actions for a single agent. Needs rewriting/copying for every other app (**M × N** integrations). | Soldering a cable directly into one laptop. |
| **MCP Server** | A standardized, running server (local `stdio` or remote HTTP) exposing live tools, resources, and prompts. | Build **once**, plug into **any** MCP client (LangGraph, Claude Desktop, Cursor, Antigravity) — **M + N** integrations, language-agnostic, isolated credentials & deps. | A **USB-C port** / kitchen appliances & live tools. |
| **Skills (`SKILL.md`)** | Markdown instructions / playbooks telling an agent *how* to perform a workflow. | Reusable know-how, conventions, and multi-step guidance—not a live server or authenticated connection. | The **recipe** (how to do it). |

> **Key takeaway:** They complement each other—a **Skill** tells the agent *how and when* to work, while an **MCP Server** provides the live tools it calls.

---

## 2026-12-26 — Working Multi-Server MCP Implementation

All three files live in `src/agentic_rag/MCP/`:
- `math_server.py` — `stdio` FastMCP server exposing `add`, `subtract`, `multiply`, `divide`, and `power`.
- `wether_server.py` — `streamable-http` FastMCP server exposing `get_weather` on `http://127.0.0.1:8000/mcp`.
- `client.py` — Starts `wether_server.py` automatically, waits for port `8000`, connects to both servers via `MultiServerMCPClient`, runs a `create_agent` using `ChatGroq(model="qwen/qwen3.8-27b")`, and terminates `wether_server.py` in `finally`.

### 1. `math_server.py` (`stdio`)

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add Two Numbers"""
    return a + b


@mcp.tool()
def subtract(a: int, b: int) -> int:
    """Subtract b from a"""
    return a - b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply Two Numbers"""
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> float:
    """Divide a by b"""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


@mcp.tool()
def power(base: float, exponent: float) -> float:
    """Raise base to the power of exponent"""
    return base ** exponent


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### 2. `wether_server.py` (`streamable-http`)

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("weather")


@mcp.tool()
async def get_weather(location: str) -> str:
    """Get the Weather"""
    return f"Its Raining Here in {location}"


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
```

### 3. `client.py` (`MultiServerMCPClient` + `create_agent`)

```python
from pathlib import Path
import asyncio
import os
import socket
import subprocess
import sys
import time

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

MATH_SERVER = str(Path(__file__).with_name("math_server.py"))
WEATHER_SERVER = str(Path(__file__).with_name("wether_server.py"))


def wait_for_port(host: str, port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex((host, port)) == 0:
                return
        time.sleep(0.2)
    raise TimeoutError(f"Weather server did not start on {host}:{port} in {timeout}s")


async def main():
    weather_proc = subprocess.Popen([sys.executable, WEATHER_SERVER])
    try:
        wait_for_port("127.0.0.1", 8000)

        client = MultiServerMCPClient(
            {
                "math": {
                    "command": sys.executable,
                    "args": [MATH_SERVER],
                    "transport": "stdio",
                },
                "weather": {
                    "url": "http://127.0.0.1:8000/mcp",
                    "transport": "streamable_http",
                },
            }
        )

        tools = await client.get_tools()
        model = ChatGroq(model="qwen/qwen3.8-27b")

        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt="You are a helpful assistant that uses math and weather tools.",
        )

        math_response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "What is (3 + 5) * 12?"}]}
        )
        print("Math:", math_response["messages"][-1].content)

        weather_response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "What is the weather in Tokyo?"}]}
        )
        print("Weather:", weather_response["messages"][-1].content)
    finally:
        weather_proc.terminate()
        weather_proc.wait(timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
```

### 4. Observed Output (`python client.py`, Windows PowerShell)

```text
Math: The answer is **96**.

Here's the breakdown:
- 3 + 5 = 8
- 8 × 12 = 96
Weather: It's currently raining in Tokyo. 🌧️
```

### 5. Troubleshooting & Notes

| Observed Error / Log | Cause | Fix / Explanation |
| :--- | :--- | :--- |
| `mcp.shared.exceptions.McpError: Connection closed` | `math_server.py` crashed on startup due to `from mcp.server.mcp import FastMCP`. | Use `from mcp.server.fastmcp import FastMCP`, and launch with `sys.executable` instead of `"python"`. |
| `httpx.ConnectError: All connection attempts failed` | `wether_server.py` was not running on `http://127.0.0.1:8000/mcp`. | Auto-start `wether_server.py` with `subprocess.Popen` + `wait_for_port(...)` (and terminate in `finally`). |
| `Error in standalone SSE writer` (`anyio.ClosedResourceError`) | Logged when the client closes the HTTP session (`DELETE /mcp 200 OK`). | Benign MCP SDK log; tool call already succeeded. |
