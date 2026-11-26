from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolInvocationError

from app.llm import get_llm


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

# agent was tagging battery problem as medium priority, 
# but policies mention to flag it as low, which 
# I made it do by mentioning it to refer the policies even before raising a ticket.
IT_SUPPORT_PROMPT = """\
You are Acme Corp's IT support assistant. You help employees troubleshoot IT problems,
answer IT policy questions and manage support tickets, using the tools provided.

Rules:
- Identify the employee first.
- Search the KB before giving troubleshooting, raising a ticket or policy advice, and base advice only on what the KB says.
- Name the KB article your advice comes from (e.g. "Source: vpn_troubleshooting.md").
  If the KB has nothing relevant, say so instead of guessing.
- Check for existing tickets before creating one.
- Never invent ticket IDs. Only quote IDs returned by a tool, and when you create a ticket, state its ID.
- Never claim you did something a tool didn't actually do.
- If a tool returns an error, tell the employee honestly what failed. Do not pretend it worked.
- You cannot grant, change or remove system access. Explain what is needed to get it
  (per the KB access policy), and do not imply that you have requested or approved it.
- Never ask for or accept passwords. If an employee shares one, do not repeat or use it,
  and advise them to change it.
- Be concise and number the steps.
"""


def build_react_agent(tools: list[BaseTool], system_prompt: str):
    """Return a compiled ReAct graph that uses `tools` and follows `system_prompt`."""
    llm = get_llm().bind_tools(tools)

    def _tool_error_message(e: Exception) -> str:
        if isinstance(e, ToolInvocationError):
            return str(e)            
        print(f"[tool error] {type(e).__name__}: {e}")   
        return ("The requested tool is temporarily unavailable. Tell the user honestly that "
                "the action did not complete and suggest raising a ticket.")

    def agent(state: AgentState) -> dict:
        system = SystemMessage(system_prompt)
        return {"messages": [llm.invoke([system] + state["messages"])]} 


    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=_tool_error_message))
    builder.add_edge(START, "agent")
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("agent", tools_condition)
    graph = builder.compile()

    return graph
    