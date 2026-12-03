import operator
import sqlite3
from typing import Annotated, TypedDict, cast

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import RunnableConfig


class S(TypedDict):
    log: Annotated[list[str], operator.add]   # conversation-scoped: appends forever
    turn_steps: int                           # turn-scoped: overwritten by each input

def node(s: S) -> dict:
    return {"log": [f"node saw {len(s['log'])} earlier entries"], "turn_steps": s["turn_steps"] + 1}

builder = StateGraph(S)
builder.add_node("n", node)
builder.add_edge(START, "n")
builder.add_edge("n", END)

conn = sqlite3.connect("data/demo_checkpoints.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(conn))

for thread in ["alice", "bob"]:
    cfg = {"configurable": {"thread_id": thread}}
    cfg = cast(RunnableConfig, cfg)
    out = graph.invoke({"log": [f"hello from {thread}"], "turn_steps": 0}, cfg)
    print(thread, "→", out)

cfg = {"configurable": {"thread_id": "alice"}}
cfg = cast(RunnableConfig, cfg)
print("\nalice saved checkpoints:", len(list(graph.get_state_history(cfg))))
print("alice current state:", graph.get_state(cfg).values)