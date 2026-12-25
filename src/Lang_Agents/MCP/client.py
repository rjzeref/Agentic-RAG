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
