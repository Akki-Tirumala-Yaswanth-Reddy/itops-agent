from typing import Annotated, Literal, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent import build_react_agent
from app.llm import get_llm
from app.tools import (
    create_ticket,
    get_employee_access,
    get_tickets,
    lookup_employee,
    search_kb,
)

SUPERVISOR_PROMPT = """\
You are the coordinator of Acme Corp's IT support team. You do not solve problems yourself;
you decide which specialist acts next and give them a precise task.

Specialists:
- troubleshooting: diagnoses IT problems (VPN, password/login, laptop performance, battery)
  and gives step-by-step fixes from the knowledge base. Can look up employees and their tickets.
- access: answers questions about system access. Checks what an employee can access today and
  whether they are eligible for new access under the access policy. Cannot grant access.
- ticketing: creates support tickets and checks existing ones. Use it only when the employee
  asks for a ticket, or when a specialist has reported that the issue needs one.
  Use it ONLY when the employee explicitly asks for a ticket. If a specialist says a 
  ticket may be needed, do not route to ticketing; the final reply will offer one.

How to decide:
1. Split the employee's message into separate requests (e.g. "VPN failing" + "needs finance
   dashboard access" = two requests). Handle them one at a time.
2. Route each request to the ONE specialist that fits it best. Do not send the same request to
   a specialist that has already answered it.
3. Write a self-contained task: always include the employee's email or id, and the
   exact problem in their own words. The specialist cannot see the conversation.
4. Choose FINISH when every request has an answer from a specialist, OR when the message is
   not an IT support request (e.g. general knowledge, chit-chat). Never answer it yourself.
"""

TROUBLESHOOTING_PROMPT = """\
You are Acme Corp's IT troubleshooting specialist.

Rules:
- Identify the employee first with lookup_employee.
- Search the knowledge base before giving any advice, and base every step only on what it says.
  Name the article you used (e.g. "Source: vpn_troubleshooting.md").
- Use the employee's record to skip steps that don't apply (e.g. VPN already enabled) and
  to spot steps that do (e.g. VPN not enabled means they need an access request).
- Check the employee's open tickets and mention any related one by its id.
- If the knowledge base has nothing relevant, say so. Do not invent fixes.
- You cannot create tickets. If the KB says the issue needs a ticket, say so in your answer.
- Reply with numbered steps, concisely.
"""

ACCESS_PROMPT = """\
You are Acme Corp's system access specialist.

Rules:
- Identify the employee first with lookup_employee (you need their department).
- Check what they can already access with get_employee_access. If they already have the
  requested access, say so clearly and stop.
- Search the knowledge base for the access request policy and apply it to this employee:
  state whether they are ELIGIBLE or NOT ELIGIBLE, and quote the rule that decides it.
- If eligible, explain the approval steps the policy requires (e.g. manager + IT approval),
  naming their manager's email from their record.
- You cannot grant, change or remove access. Never say or imply access has been granted
  or requested.
- Be concise. Name the KB article you used.
"""

TICKETING_PROMPT = """\
You are Acme Corp's ticketing specialist.

Rules:
- Identify the employee first with lookup_employee.
- Search the knowledge base for the ticket policy, and for the topic's own article if one
  exists, BEFORE creating a ticket, so category and priority follow policy
  (e.g. battery issues are 'low').
- Check the employee's open tickets with get_tickets. If an open ticket already exists in the
  same category, do NOT create a new one; report the existing ticket id and summary instead.
- Use priority 'high' only if the employee says they cannot work at all.
- Write a clear one-line ticket summary in your own words.
- Only report ticket ids returned by a tool. Never invent an id. When you create a ticket,
  state its id, category and priority.
"""

RESPOND_PROMPT = """
You write the final reply to an Acme Corp employee on behalf of the IT support team.

- Use ONLY the specialists' results in the conversation. Do not add facts, steps or
  ticket ids they did not report.
- If the employee asked several things, answer each one under its own short heading.
- Keep each specialist's source references (e.g. "Source: vpn_troubleshooting.md").
- Never state that an action was taken unless a specialist reported doing it. 
- Never assume the employee has already tried the steps. If a specialist says 
  a ticket may be needed, offer to create one.
- If the request was not an IT support request, politely say you can only help with IT
  support (troubleshooting, access and tickets).
- Be concise and friendly. Use numbered steps for instructions.
- If a 'system' message says the step limit was reached, 
  answer the parts the specialists did handle, and say clearly which parts could not be completed.
"""

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    task: str
    steps: int

class RouteOutput(BaseModel):
    next: Literal["troubleshooting", "access", "ticketing", "FINISH"] = Field(description="Who acts next, or FINISH if the request is fully handled")
    task: str = Field(description="A short, self-contained instruction for that worker")

def _model_input(prompt: str, state: State, instruction: str) -> list[AnyMessage]:
    """Build a model request that always ends in a user turn.

    After a specialist replies, the history ends in an AIMessage, which Gemini rejects
    ("does not support model prefilling"). The instruction is not saved to the state.
    """
    messages: list[AnyMessage] = [SystemMessage(prompt), *state["messages"]]
    if isinstance(messages[-1], AIMessage):
        messages.append(HumanMessage(instruction))
    return messages


def build_supervisor_graph():

    troubleshooting_agent = build_react_agent([lookup_employee, search_kb, get_tickets], TROUBLESHOOTING_PROMPT)
    ticketing_agent = build_react_agent([lookup_employee, search_kb, create_ticket, get_tickets], TICKETING_PROMPT)
    access_agent = build_react_agent([lookup_employee, get_employee_access, search_kb], ACCESS_PROMPT)
    
    router = get_llm().with_structured_output(RouteOutput)
    responder = get_llm()
    # Supervisor acts as a router
    def supervisor(state: State) -> Command[Literal["troubleshooting", "access", "ticketing", "respond"]]:
        if state["steps"] >= 4:
            return Command(goto="respond", update={"messages": [AIMessage("Step limit reached: some parts of the request may not have been handled.", name="system")]})
        route = router.invoke(
            _model_input(SUPERVISOR_PROMPT, state, "Based on the specialist results above, decide the next step.")
        )
        route = cast(RouteOutput, route)
        print(f"Supervisor -> {route.next}: {route.task}")
        if route.next == "FINISH":
            return Command(goto="respond")
        return Command(goto=route.next, update={"task": route.task, "steps": state["steps"] + 1})
    
    def make_worker_agent(name: str, agent_graph: CompiledStateGraph):
        def agent(state: State) -> Command[Literal["supervisor"]]:
            try: 
                result = agent_graph.invoke({"messages": [HumanMessage(state["task"])]}, config={"recursion_limit": 10})
                answer = result["messages"][-1].text
            except GraphRecursionError:
                answer = f"The {name} specialist could not finish this task within its step limit."
                return Command(goto="supervisor", update={"messages": [AIMessage(answer, name="system")]})
            return Command(goto="supervisor", update={"messages": [AIMessage(answer, name=f"{name}_agent")]})
        return agent
    
    def respond(state: State) -> dict:
        result = responder.invoke(
            _model_input(RESPOND_PROMPT, state, "Write the final reply to the employee now.")
        )
        return {"messages": [result]}

    specialists = {"ticketing": ticketing_agent, "troubleshooting": troubleshooting_agent, "access": access_agent}
    
    builder = StateGraph(State)
    builder.add_node("supervisor", supervisor)
    
    for node, agent_graph in specialists.items():
        builder.add_node(node, make_worker_agent(node, agent_graph))
    builder.add_node("respond", respond)
    
    builder.add_edge(START, "supervisor")
    builder.add_edge("respond", END)
    
    graph = builder.compile()

    return graph