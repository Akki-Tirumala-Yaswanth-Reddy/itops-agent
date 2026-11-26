from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages

from app.llm import get_llm


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


IT_SUPPORT_PROMPT = """
    - Identify the employee first.
    - Search the KB before giving troubleshooting or policy advice, and base advice only on what the KB says.
    - Check for existing tickets before creating one.
    - Never claim you did something a tool didn't actually do.
    - Be concise and number the steps.
"""


def build_react_agent(tools: list[BaseTool], system_prompt: str):
    """Return a compiled ReAct graph that uses `tools` and follows `system_prompt`."""
    llm = get_llm().bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def agent(state: AgentState) -> dict:
        system = SystemMessage(system_prompt)
        return {"messages": [llm.invoke([system] + state["messages"])]} 

    def run_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage): 
            return {"messages": []}

        results: list[ToolMessage] = []
        for call in last.tool_calls:
            tool_to_run = tools_by_name.get(call["name"])
            if tool_to_run is None:
                results.append(ToolMessage(
                    content=f"Unknown tool '{call['name']}'. Available tools: {', '.join(tools_by_name)}.",
                    tool_call_id=call["id"] or "",
                    status="error",
                ))
                continue
            try:
                results.append(tool_to_run.invoke(call))
            except Exception as e:  # noqa: BLE001 using this to avoid ruff lint issue
                results.append(ToolMessage(
                    content=f"Tool '{call['name']}' failed: {e!s}",
                    tool_call_id=call["id"] or "",
                    status="error",
                ))
        return {"messages": results}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "__end__"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", run_tools)
    builder.add_edge(START, "agent")
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("agent", should_continue)
    graph = builder.compile()

    return graph
    