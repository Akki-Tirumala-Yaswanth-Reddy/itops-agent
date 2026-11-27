import time
from typing import cast

from langchain_core.messages import HumanMessage

from app.supervisor import State, build_supervisor_graph

QUESTIONS = [
    "I'm priya@acme.com. My laptop VPN keeps failing and I need access to the finance dashboard.",
    "I'm sneha@acme.com, I need access to the finance dashboard.",
    "I'm sneha@acme.com, my laptop battery drains fast, please raise a ticket.",
    "What's the capital of France?",
]

graph = build_supervisor_graph()

for i, q in enumerate(QUESTIONS, 1):
    print(f"\n{'=' * 20} Q{i}: {q}")
    start = time.perf_counter()
    out = graph.invoke(cast(State, {"messages": [HumanMessage(q)], "steps": 0}))
    for m in out["messages"][1:-1]:                     # specialist answers (outer level only)
        print(f"  [{m.name}] {m.text[:150]}...")
    print(f"\nFINAL REPLY:\n{out['messages'][-1].text}")
    print(f"({time.perf_counter() - start:.1f}s)")