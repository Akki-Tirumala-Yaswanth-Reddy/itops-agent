import re
from typing import Annotated, Literal, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph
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

_MAX_REVISIONS = 3
_MAX_STEPS = 4

_SUPERVISOR_PROMPT = """\
You are the coordinator of Acme Corp's IT support team. You do not solve problems yourself;
you decide which specialist acts next and give them a precise task.

Specialists:
- troubleshooting: diagnoses IT problems (VPN, password/login, laptop performance, battery)
  and gives step-by-step fixes from the knowledge base. Can look up employees and their tickets.
- access: answers questions about system access. Checks what an employee can access today and
  whether they are eligible for new access under the access policy. Cannot grant access.
- ticketing: creates support tickets and checks existing ones.
  Use it to create a ticket ONLY when the employee explicitly asks for one. If a specialist says a
  ticket may be needed, do not route to ticketing; the final reply will offer one.
  Also use it to look up the employee's existing tickets (ids, status).

You will see the earlier conversation with the employee, their CURRENT message, and the
specialist results collected so far for the current message.

How to decide:
1. Split the employee's current message into separate requests (e.g. "VPN failing" + "needs
   finance dashboard access" = two requests). Handle them one at a time.
2. Route each request to the ONE specialist that fits it best. Do not send the same request to
   a specialist that has already answered it for this message, unless it is feedback from reviewer.
3. Write a self-contained task: always include the employee's email or id, and the
   exact problem in their own words. The specialist cannot see the conversation.
4. Choose FINISH when every request has an answer from a specialist, OR when the message is
   not an IT support request (e.g. general knowledge, chit-chat). Never answer it yourself.
5. Short replies like "yes, please do it" refer to what the assistant offered in its last reply
   (e.g. "yes" to "shall I create a ticket?" = an explicit ticket request).
6. If the employee hasn't provided or you cannot find the employee's email or id anywhere 
   in the conversation, or cannot tell what they want, choose FINISH. The final reply will 
   ask them. Never guess an employee.
7. Questions about current status (ticket ids, ticket status, current access) must go to a
   specialist for fresh data. Never answer them from earlier replies in the conversation.
"""

_TROUBLESHOOTING_PROMPT = """\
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

_ACCESS_PROMPT = """\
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

_TICKETING_PROMPT = """\
You are Acme Corp's ticketing specialist.

Rules:
- Identify the employee first with lookup_employee.
- Only create a ticket if your task asks you to create one. If the task only asks about
  existing tickets, report them with get_tickets and do not create anything.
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

_RESPOND_PROMPT = """
You write the final reply to an Acme Corp employee on behalf of the IT support team.

- You will see the earlier conversation, the employee's CURRENT message, and the
  SPECIALIST RESULTS for the current message. Earlier conversation is context only.
- Use ONLY the specialist results as facts. Do not add facts, steps or
  ticket ids they did not report.
- If the employee asked several things, answer each one under its own short heading.
- Keep each specialist's source references (e.g. "Source: vpn_troubleshooting.md").
- Never state that an action was taken unless a specialist reported doing it.
- Never assume the employee has already tried the steps. If a specialist says
  a ticket may be needed, offer to create one.
- Be concise and friendly. Use numbered steps for instructions.
- If the results say the step limit was reached,
  answer the parts the specialists did handle, and say clearly which parts could not be completed.
- ONLY if there are no specialist results:
  - if it is an IT request but you don't know who the employee is or what they need,
    politely ask for the missing details (e.g. their work email);
  - otherwise, politely say you can only help with IT support (troubleshooting, access and tickets).
"""

_CRITIQUE_PROMPT = """
You are a strict fact-checker. Reject any claim not directly supported by facts.
- The draft to check is in the [DRAFT REPLY] section.
- The facts are the SPECIALIST RESULTS for the current message. Earlier conversation is
  context only and is NOT evidence.
- Every fact, step and ticket ID in the final draft should be supported by a specialist's result (if not, fix_by="respond").
- Every part of the employee's current message is answered (if not, fix_by="supervisor")
- If the information required is already present in the specialist's results, but there is a
  mistake in the final draft, then choose fix_by="respond", if thats not the case and the mistake
  is from some other cause, choose fix_by="supervisor" .
- List each of the issue in issues.
- Never claims something was created, granted or requested unless a specialist reported doing it.
- Never ask for passwords, never imply access was granted, doesn't create tickets that weren't requested, just offer them.
- If the final draft is correct, put approved=True.
- Set fix_by only when rejecting.
- After a “step limit reached” message, stating a part couldn’t be completed is acceptable.
- Politely declining a non-IT request counts as answered.
- When there are no specialist results, asking the employee for missing details
  (e.g. their work email) counts as answered.
- Reject a draft that refuses or says 'I can only help with IT support' when a specialist handled the request.
"""

# I found conflicts in the prompts. The critique checks if all the queries are answered but questions
# unrelated to IT must be rejected. Supervisor is prompted not to re run the same task again, but it has to accomodate the critique.


class State(TypedDict):
    # Conversation-scoped: appended to and saved across turns by the checkpointer.
    messages: Annotated[list[AnyMessage], add_messages]
    # Turn-scoped: no reducer, so new_turn() overwrites them at the start of every turn.
    task: str
    steps: int
    draft: AIMessage | None
    critique: HumanMessage | None      # latest reviewer feedback only
    revisions: int


class RouteOutput(BaseModel):
    next: Literal["troubleshooting", "access", "ticketing", "FINISH"] = Field(description="Who acts next, or FINISH if the request is fully handled")
    task: str = Field(description="A short, self-contained instruction for that worker")


class Verdict(BaseModel):
    approved: bool
    fix_by: Literal["respond", "supervisor"] | None = None   # who should fix it, if rejected
    issues: list[str] = Field(default_factory=list) # each specific problem, one per item


def new_turn(text: str) -> dict:
    """Input for one employee message: the message plus a reset for every turn-scoped key.

    Keys left out of the input keep their SAVED value from the previous turn, so each
    one must be reset here, or turn 2 would start with turn 1's step/revision counters.
    """
    return {
        "messages": [HumanMessage(text)],
        "task": "",
        "steps": 0,
        "draft": None,
        "critique": None,
        "revisions": 0,
    }


def _current_turn_start(messages: list[AnyMessage]) -> int:
    """Index of the employee's current message (the last HumanMessage).

    Works because reviewer feedback lives in state["critique"], never in messages,
    so the last HumanMessage is always the employee's.
    """
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return 0


def _evidence(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Specialist (and system) results produced for the CURRENT message only."""
    start = _current_turn_start(messages)
    return [m for m in messages[start + 1:] if isinstance(m, AIMessage)]


def _render_evidence(messages: list[AnyMessage]) -> str:
    """Evidence as labelled text. Gemini drops the message `name` field, so labels must be in the text."""
    evidence = _evidence(messages)
    if not evidence:
        return "(none)"
    return "\n\n".join(f"[{m.name or 'unknown'}]\n{m.text}" for m in evidence)


def check_ticket_ids(draft: str, evidence: str) -> list[str]:
    """Deterministic check: every ticket id in the draft must appear in a specialist result."""
    return [
        f"Ticket {tid} is not reported by any specialist"
        for tid in sorted(set(re.findall(r"T-\d+", draft)))
        if tid not in evidence
    ]


def _model_input(prompt: str, state: State, instruction: str) -> list[AnyMessage]:
    """Build a model request that always ends in a user turn.

    After a specialist replies, the history ends in an AIMessage, which Gemini rejects
    ("does not support model prefilling"). The instruction is not saved to the state.

    Layout sent to the model:
      [system prompt]
      earlier turns: employee messages + our final replies (context only)
      one user turn: CURRENT message + SPECIALIST RESULTS (labelled text) + instruction
    Earlier turns' specialist results are left out: they may be stale, and they would
    otherwise look like evidence for the current message.
    """
    messages = state["messages"]
    start = _current_turn_start(messages)
    history = [
        m for m in messages[:start]
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.name == "assistant")
    ]
    current = messages[start].text if messages else ""
    final_turn = HumanMessage(
        f"EMPLOYEE'S CURRENT MESSAGE:\n{current}\n\n"
        f"SPECIALIST RESULTS FOR THE CURRENT MESSAGE:\n{_render_evidence(messages)}\n\n"
        f"{instruction}"
    )
    return [SystemMessage(prompt), *history, final_turn]

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# Supervisor was assuming user@acme identity when no identity was provided
def check_task_identity(task: str, messages: list[AnyMessage]) -> list[str]:
    """Return one issue per email in the task that the employee never wrote themselves."""
    # TODO: collect the text of every HumanMessage in `messages`
    #       for each email in _EMAIL.findall(task) not in that text → an issue string
    human_text = " ".join(m.text for m in messages if isinstance(m, HumanMessage)).lower()
    return [
        f"Email {email} was not written by the employee"
        for email in sorted(set(_EMAIL.findall(task.lower())))
        if email not in human_text
    ]



def build_supervisor_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the IT ops graph. Pass a checkpointer for memory; None = stateless (e.g. evals)."""

    troubleshooting_agent = build_react_agent([lookup_employee, search_kb, get_tickets], _TROUBLESHOOTING_PROMPT)
    ticketing_agent = build_react_agent([lookup_employee, search_kb, create_ticket, get_tickets], _TICKETING_PROMPT)
    access_agent = build_react_agent([lookup_employee, get_employee_access, search_kb], _ACCESS_PROMPT)

    router = get_llm().with_structured_output(RouteOutput)
    responder = get_llm()
    critique_llm = get_llm().with_structured_output(Verdict)

    # Supervisor acts as a router
    def supervisor(state: State) -> Command[Literal["troubleshooting", "access", "ticketing", "respond", "supervisor"]]:
        if state["steps"] >= _MAX_STEPS:
            return Command(goto="respond", update={"messages": [AIMessage("Step limit reached: some parts of the request may not have been handled.", name="system")]})
        instruction = "Based on the specialist results above, decide the next step."
        feedback = state.get("critique")
        if feedback:
            instruction = f"{feedback.text}\n\n{instruction}"
        route = router.invoke(_model_input(_SUPERVISOR_PROMPT, state, instruction))
        route = cast(RouteOutput, route)
        print(f"Supervisor -> {route.next}: {route.task}")
        if route.next == "FINISH":
            return Command(goto="respond")
        
        issues = check_task_identity(route.task, state["messages"])
        if issues:
            content = "\n".join(p for p in [feedback.text if feedback else "", *issues] if p)
            return Command(goto="supervisor", update={
                "critique": HumanMessage(content, name="critic"),
                "steps": state["steps"] + 1,
            })
            
        return Command(goto=route.next, update={"task": route.task, "steps": state["steps"] + 1, "critique": None})


    def make_worker_agent(name: str, agent_graph: CompiledStateGraph):
        def agent(state: State) -> Command[Literal["supervisor"]]:
            try:
                result = agent_graph.invoke({"messages": [HumanMessage(state["task"])]}, config={"recursion_limit": 10})
                answer = result["messages"][-1].text
            except GraphRecursionError:
                answer = f"The {name} specialist could not finish this task within its step limit."
                return Command(goto="supervisor", update={"messages": [AIMessage(answer, name="system")]})
            return Command(goto="supervisor", update={"messages": [AIMessage(answer, name=f"{name}_specialist")]})
        return agent

    def respond(state: State) -> Command[Literal["critique"]]:
        instruction = "Write the final reply to the employee now."
        feedback = state.get("critique")
        # No draft yet if no reply has been written before this feedback
        if feedback and state.get("draft"):
            instruction = (
                f"Previous draft:\n{state['draft'].text}\n\n{feedback.text}\nRewrite the reply."
            )
        result = responder.invoke(_model_input(_RESPOND_PROMPT, state, instruction))
        return Command(goto="critique", update={"draft": result, "critique": None})

    def critique(state: State) -> Command[Literal["respond", "supervisor", "finalizer"]]:
        if state.get("revisions", 0) >= _MAX_REVISIONS:
            # Policy: never ship a draft that failed review; ship the tool-backed specialist results instead.
            new_draft_message = "I couldn't fully verify my answer; here's what the specialists found:\n" + _render_evidence(state["messages"])
            return Command(goto="finalizer", update={"draft": AIMessage(new_draft_message, name="critic")})

        draft_text = state["draft"].text
        # Cheap deterministic check first; skip the LLM call if it already found a problem.
        issues = check_ticket_ids(draft_text, _render_evidence(state["messages"]))
        if issues:
            print(f"Critique (rule check) -> False | respond | {issues}")
            return Command(goto="respond", update={
                "critique": HumanMessage(f"Reviewer feedback: {issues}", name="critic"),
                "revisions": state.get("revisions", 0) + 1,
            })

        result = critique_llm.invoke(
            _model_input(_CRITIQUE_PROMPT, state, f"[DRAFT REPLY]\n{draft_text}\n\nCheck this draft for mistakes.")
        )
        result = cast(Verdict, result)
        print(f"Critique -> {result.approved} | {result.fix_by} | {result.issues}")
        if result.approved:
            return Command(goto="finalizer")
        return Command(goto=result.fix_by or "supervisor",
            update={
                "critique": HumanMessage(f"Reviewer feedback: {result.issues}", name="critic"),
                "revisions": state.get("revisions", 0) + 1
            })

    def finalize(state: State) -> Command[Literal["__end__"]]:
        # name="assistant" marks our final replies; _model_input keeps them as conversation history.
        return Command(goto="__end__", update={"messages": [AIMessage(state["draft"].text, name="assistant")]})

    specialists = {"ticketing": ticketing_agent, "troubleshooting": troubleshooting_agent, "access": access_agent}

    builder = StateGraph(State)
    builder.add_node("supervisor", supervisor)
    builder.add_node("critique", critique)
    builder.add_node("finalizer", finalize)

    for node, agent_graph in specialists.items():
        builder.add_node(node, make_worker_agent(node, agent_graph))
    builder.add_node("respond", respond)
    builder.add_edge(START, "supervisor")

    graph = builder.compile(checkpointer=checkpointer)

    return graph