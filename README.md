# Building AI Agents with LangGraph

Hands-on Jupyter notebooks for building AI agents with [LangGraph](https://github.com/langchain-ai/langgraph), step by step: from a single-node chatbot to a tool-using ReAct agent with memory, human-in-the-loop approval, and LangSmith tracing.

The notebooks use Groq-hosted `openai/gpt-oss-20b` as the LLM and [Tavily](https://tavily.com) for web search.

## Notebooks

Work through them in this order:

| # | Notebook | What it covers |
|---|---|---|
| 1 | [`Basicchatbot.ipynb`](Basicchatbot.ipynb) | State, nodes and edges; `invoke` vs `stream`; tool calling with Tavily search and a custom `multiply` tool; the **ReAct** loop; conversation **memory** with `MemorySaver` and `thread_id`; `stream_mode="updates"` vs `"values"` |
| 2 | [`Humanintheloop.ipynb`](Humanintheloop.ipynb) | **Human-in-the-loop**: a `human_assistance` tool calls `interrupt()` to pause the graph, and the run is resumed with `Command(resume=...)` |
| 3 | [`Debugging.ipynb`](Debugging.ipynb) | **LangSmith tracing**: logging every run to see which tools were called, with which arguments, and what they returned |

## Concepts at a glance

**Graph basics.** A LangGraph app is a graph of:
- **State**: shared data passed between nodes. Here it's a `messages` list with the `add_messages` reducer, which appends new messages instead of overwriting them.
- **Nodes**: Python functions that read the state and return an update.
- **Edges**: the control flow between nodes, including conditional edges.

**ReAct agent.** The LLM decides whether it needs a tool, `ToolNode` runs it, and the result goes back to the LLM until it can answer:

```
START → LLM ──tool call?── yes → tools ──┐
         ▲                               │
         └───────────────────────────────┘
              │
              no → END
```

**Memory.** Compiling with a checkpointer (`graph_builder.compile(checkpointer=MemorySaver())`) saves the state after every step. Calls that share the same `thread_id` continue the same conversation.

**Human-in-the-loop.** `interrupt()` inside a tool pauses the graph and saves its state. `Command(resume={"data": ...})` on the same `thread_id` continues the run, and the resume value becomes the tool's result.

**Tracing.** With `LANGSMITH_TRACING="true"` and a LangSmith API key set, every run is recorded at [smith.langchain.com](https://smith.langchain.com).

## Setup

### 1. Create an environment and install the packages

```bash
conda create -n langchain python=3.11
conda activate langchain
pip install langgraph langchain langchain-groq langchain-tavily python-dotenv langsmith jupyter
```

Tested with Python 3.11, `langgraph` 1.2, `langchain` 1.5, `langchain-groq` 1.2, `langchain-tavily` 0.2 and `langsmith` 0.16.

### 2. Add your API keys

Create a `.env` file in the repo root:

```env
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
LANGCHAIN_API_KEY=your_langsmith_key
```

| Key | Used by | Get one at |
|---|---|---|
| `GROQ_API_KEY` | The LLM (all notebooks) | [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | Web search (notebooks 1 and 2) | [tavily.com](https://tavily.com) |
| `LANGCHAIN_API_KEY` | LangSmith tracing (notebook 3) | [smith.langchain.com](https://smith.langchain.com) |

`.env` is listed in `.gitignore`, so your keys are never committed. In `Basicchatbot.ipynb`, the Tavily key is entered at runtime with `getpass` instead.

### 3. Run the notebooks

```bash
jupyter notebook
```

Open a notebook and run the cells from top to bottom.

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| The agent answers current-events questions from outdated knowledge | The LLM decided not to call the search tool | Tell it to use the tool in a system prompt that includes today's date |
| `400 tool_use_failed ... missing properties: 'query'` | The model generated a tool call that doesn't match the tool's schema | Retry, give the model a simpler tool, or use a larger model |
| The agent doesn't remember earlier messages | The input key doesn't match the state: `"message"` instead of `"messages"`. Unknown keys are dropped silently | Use `{"messages": ...}` and the same `thread_id` |
| `cannot import name 'TavilySearch' from 'langchain_community...'` | `TavilySearch` is in the `langchain_tavily` package | `from langchain_tavily import TavilySearch` |
| `ToolNode.__init__() got an unexpected keyword argument 'tool'` | The tools list is a positional argument | `ToolNode(tools)` |
| The graph ends on a raw tool result | The `tools` node is wired to `END` | `add_edge("tools", "<llm_node>")` so the LLM writes the final answer |
