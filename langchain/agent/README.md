# LangChain Agents & Tool Calling — Notes & Examples

This module covers building **Tool-Calling Agents** in LangChain v1+ using **`create_agent`**, custom Python **`@tool`** functions, community search tools (`DuckDuckGoSearchRun`), and **`ChatGoogleGenerativeAI`** (`gemini-3.5-flash-lite`).

📓 **Google Colab Notebook:** [Open Agents Notebook in Colab](https://colab.research.google.com/drive/1TGODEuEyMvruMy9zf4iygedIodHCDZO6#scrollTo=gbs-z2fmY4pR)

---

## Core Concepts & Key Learnings

### 1. Modern LangChain v1+ `create_agent` vs. Legacy `AgentExecutor`
* **Deprecated / Relocated:** In LangChain v1+, `create_react_agent`, `AgentExecutor`, and `langchain.hub` were removed from `langchain` and moved to `langchain-classic`.
* **Modern Standard (`from langchain.agents import create_agent`):** Built on top of LangGraph, `create_agent` natively handles the **Think -> Call Tool -> Observe -> Respond** loop using Gemini's native tool-calling capabilities—without needing manual ReAct prompt templates or an `AgentExecutor` wrapper.

```python
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

agent = create_agent(
    model=llm,
    tools=[search_tool, get_weather_data],
    system_prompt="You are a helpful assistant."
)
```

---

### 2. Building Custom Tools (`@tool`)
Any Python function can be turned into an agent tool using the `@tool` decorator from `langchain_core.tools`:
* **Type hints (`city: str -> str`)** tell the LLM what arguments to pass.
* **Docstrings (`"""This function fetches..."""`)** act as the tool's description—the LLM reads the docstring to decide *when* and *how* to call the tool.

```python
from langchain_core.tools import tool
import requests

@tool
def get_weather_data(city: str) -> str:
    """
    This function fetches the current weather data for a given city.
    """
    url = f"https://weatherstack.com{city}"
    response = requests.get(url)
    return response.json()
```

---

### 3. Parsing Responses & Inspecting Agent Execution Steps
* **Extracting Clean Text (`.text` vs. `.content`):** Newer Gemini models return multimodal content blocks (`[{'type': 'text', 'text': '...', 'extras': {'signature': ...}}]`) inside `.content`. Use **`.text`** (`result["messages"][-1].text`) to extract clean plain text without signature metadata.
* **Tracing Every Step (`result["messages"]`):** `create_agent` returns the complete message trace (`HumanMessage` -> `AIMessage` with `tool_calls` -> `ToolMessage` -> final `AIMessage`), allowing you to inspect every decision the agent made:

```python
for msg in result["messages"]:
    print(f"[{msg.type.upper()}]:", msg.text or msg.tool_calls)
```

---

### 4. Troubleshooting Notes
* **DuckDuckGo (`ddgs`) DNS / Backend Errors in Colab:** `DuckDuckGoSearchRun` uses `ddgs` under the hood, which can occasionally hit DNS/backend failures (`DDGSException: DNSError`) in cloud runtimes when querying certain sub-backends. Upgrading `ddgs` (`pip install -U ddgs`) or using dedicated search APIs (such as Tavily or Google Search) provides more reliable production results.
* **API Key Security:** Always store API keys (`GOOGLE_API_KEY`, `WEATHERSTACK_API_KEY`) in `.env` or Colab Secrets (`google.colab.userdata`) rather than hardcoding them in public notebooks or Git repositories.

---

## Setup & Installation

```bash
pip install -U langchain langchain-core langchain-google-genai langchain-community ddgs requests
```
