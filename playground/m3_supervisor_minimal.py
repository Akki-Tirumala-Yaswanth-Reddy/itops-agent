from typing import Annotated, Literal, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.llm import get_llm


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    task: str      # supervisor → worker instruction (plain overwrite, no reducer)
    steps: int     # loop guard

class Route(BaseModel):
    next: Literal["weather", "math", "FINISH"] = Field(description="Who acts next, or FINISH if the request is fully handled")
    task: str = Field(description="A short, self-contained instruction for that worker")

router = get_llm().with_structured_output(Route)
SUPERVISOR = SystemMessage("""You coordinate two workers:
- weather: knows current weather for any city
- math: does arithmetic
Look at the conversation. Pick the next worker and give it a precise task, or FINISH when
every part of the user's request has an answer from a worker.""")

def supervisor(state: State) -> Command[Literal["weather", "math", "respond"]]:
    # with_structured_output is typed as returning dict | BaseModel, so tell the checker which
    route = cast(Route, router.invoke([SUPERVISOR] + state["messages"]))
    print(f"  supervisor → {route.next}: {route.task}")
    if route.next == "FINISH" or state["steps"] >= 4:
        return Command(goto="respond")
    return Command(goto=route.next, update={"task": route.task, "steps": state["steps"] + 1})

def weather(state: State) -> Command[Literal["supervisor"]]:
    return Command(goto="supervisor",
                   update={"messages": [AIMessage("Kochi: 31°C, heavy rain.", name="weather")]})

def math(state: State) -> Command[Literal["supervisor"]]:
    return Command(goto="supervisor",
                   update={"messages": [AIMessage("31 × 2 = 62", name="math")]})

def respond(state: State) -> dict:
    reply = get_llm().invoke([SystemMessage("Write one short, friendly reply to the user using the workers' results.")]
                             + state["messages"])
    return {"messages": [reply]}

builder = StateGraph(State)
for name, fn in [("supervisor", supervisor), ("weather", weather), ("math", math), ("respond", respond)]:
    builder.add_node(name, fn)
builder.add_edge(START, "supervisor")
builder.add_edge("respond", END)      # no edges needed for the rest: Command does the routing
graph = builder.compile()

out = graph.invoke({"messages": [HumanMessage("What's the weather in Kochi, and what's double the temperature?")],
                    "task": "",
                    "steps": 0})
print("\nFINAL:", out["messages"][-1].content)