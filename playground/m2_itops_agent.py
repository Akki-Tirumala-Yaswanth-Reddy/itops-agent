from langchain_core.messages import HumanMessage

from app.agent import IT_SUPPORT_PROMPT, build_react_agent
from app.tools import ALL_TOOLS

agent = build_react_agent(ALL_TOOLS, IT_SUPPORT_PROMPT)
questions = [
    "I'm priya@acme.com, my VPN keeps failing. What should I do?", 
    "I'm arjun@acme.com, my VPN disconnects constantly, please raise a ticket.",
    "I'm ghost@acme.com, I can't log in.",
    "I'm priya@acme.com, my laptop battery drains fast. Please raise a ticket."
]

que = ["I'm priya@acme.com, my laptop battery drains fast. Please raise a ticket."]

for i, question in enumerate(que):
    print(f"\n{i} Question: {"=" * 6}")
    for step in agent.stream(
        {"messages": [HumanMessage(question)]},
        config={"recursion_limit": 10},
        stream_mode="updates"
    ):
        for node, update in step.items():
            for msg in update["messages"]:  # a node can add several messages (parallel tool calls)
                print(f"[{node}] {msg.type}: {msg.text or msg.tool_calls}")