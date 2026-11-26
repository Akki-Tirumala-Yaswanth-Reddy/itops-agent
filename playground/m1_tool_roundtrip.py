from langchain_core.messages import BaseMessage, HumanMessage

from app.llm import get_llm
from app.tools import ALL_TOOLS

llm = get_llm().bind_tools(ALL_TOOLS)
tools_by_name = {t.name: t for t in ALL_TOOLS}   # lookup table: "search_kb" -> the tool object

messages: list[BaseMessage] = [HumanMessage("I'm priya@acme.com, my VPN keeps failing. What should I do?")]

# Round 1: the model decides which tools it wants
ai_msg = llm.invoke(messages)
print("ROUND 1 — model asked for:")
for call in ai_msg.tool_calls:
    print("  ", call["name"], call["args"])
messages.append(ai_msg)

# We execute every requested call (there may be several in one turn)
for call in ai_msg.tool_calls:
    tool_msg = tools_by_name[call["name"]].invoke(call)
    print("  →", tool_msg.content[:120].replace("\n", " "), "...")
    messages.append(tool_msg)

# Round 2: one more model call, but we do NOT loop
final = llm.invoke(messages)
print("\nROUND 2 — text:", final.content or "(empty)")
print("ROUND 2 — still wants tools:", final.tool_calls)