"""Milestone 5 test: multi-turn memory with a SQLite checkpointer.

Run twice:
  uv run python -m playground.m5_memory first    # thread A turns 1-2, thread B turn 1
  uv run python -m playground.m5_memory second   # NEW process: thread A turn 3, from saved state
"""
import sys
import time
from typing import cast

from langchain_core.runnables import RunnableConfig

from app.memory import get_checkpointer
from app.supervisor import build_supervisor_graph, new_turn

graph = build_supervisor_graph(checkpointer=get_checkpointer())


def turn(thread_id: str, text: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}   # thread_id = which saved conversation
    config = cast(RunnableConfig, config)
    print(f"\n{'=' * 15} [thread {thread_id}] EMPLOYEE: {text}")
    start = time.perf_counter()
    out = graph.invoke(new_turn(text), config)
    print(f"\nFINAL REPLY:\n{out['messages'][-1].text}")

    saved = graph.get_state(config).values                # what the checkpointer stored
    print(f"\n(saved: {len(saved['messages'])} messages, steps={saved['steps']}, "
          f"revisions={saved['revisions']}, {time.perf_counter() - start:.1f}s)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "first"
    if mode == "first":
        turn("A", "I'm priya@acme.com, my VPN keeps failing.")
        turn("A", "Yes please, create the ticket.")
        turn("B", "Yes please, create the ticket.")
    else:
        turn("A", "What was my ticket number?")