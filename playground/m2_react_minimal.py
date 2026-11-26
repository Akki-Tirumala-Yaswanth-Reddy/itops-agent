from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages

from app.llm import get_llm


# 1. State: one key, and add_messages makes updates APPEND
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's 31°C with heavy rain in {city}."

tools = [get_weather]
tools_by_name = {t.name: t for t in tools}
llm = get_llm().bind_tools(tools)

# 2. Nodes: each returns ONLY what it adds
def agent(state: State) -> dict:
    system = SystemMessage("You are a helpful assistant. Use tools when needed.")
    return {"messages": [llm.invoke([system] + state["messages"])]}

def run_tools(state: State) -> dict:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):  # only an AIMessage can carry tool_calls
        return {"messages": []}
    return {"messages": [tools_by_name[c["name"]].invoke(c) for c in last.tool_calls]}

# 3. The loop decision
def should_continue(state: State) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "__end__"

# 4. Wire it up
builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", run_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")          # ← this edge IS the loop
graph = builder.compile()

print(graph.get_graph().draw_mermaid())     # paste into mermaid.live to see it

# 5. Stream step by step so you can watch think → act → observe
for step in graph.stream(
    {"messages": [HumanMessage("Should I carry an umbrella in Kochi?")]},
    config={"recursion_limit": 10},          # hard cap on steps
    stream_mode="updates",
):
    for node, update in step.items():
        print("length: ->",len(update))
        msg = update["messages"][-1]
        print(f"[{node}] {msg.type}: {msg.text or msg.tool_calls}")