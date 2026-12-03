from typing import Literal, TypedDict, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.llm import get_llm

MAX_REVISIONS = 2

class State(TypedDict):
    facts: str
    question: str
    draft: str
    critique: str
    revisions: int

class Verdict(BaseModel):
    approved: bool = Field(description="True only if every claim in the draft is supported by FACTS")
    feedback: str = Field(description="If not approved: exactly what to fix. Empty if approved.")

writer_llm = get_llm(temperature=0)          # deliberately creative, so it makes mistakes
critic_llm = get_llm().with_structured_output(Verdict)

def writer(state: State) -> dict:
    prompt = f"FACTS: {state['facts']}\nWrite an enthusiastic 2-sentence reply to: {state['question']}"
    if state["critique"]:
        prompt += f"\n\nYour previous draft was REJECTED. Fix this: {state['critique']}"
    draft = writer_llm.invoke([HumanMessage(prompt)]).text
    print(f"\n✍️  draft #{state['revisions'] + 1}: {draft}")
    return {"draft": draft}

def critic(state: State) -> Command[Literal["writer", "__end__"]]:
    verdict = critic_llm.invoke([
        SystemMessage("You are a strict fact-checker. Reject any claim not directly supported by FACTS."),
        HumanMessage(f"FACTS: {state['facts']}\n\nDRAFT: {state['draft']}"),
    ])
    verdict = cast(Verdict, verdict)
    print(f"🧐 critic: approved={verdict.approved} {verdict.feedback}")
    if verdict.approved or state["revisions"] >= MAX_REVISIONS:
        return Command(goto="__end__")
    return Command(goto="writer", update={"critique": verdict.feedback,
                                          "revisions": state["revisions"] + 1})

builder = StateGraph(State)
builder.add_node("writer", writer)
builder.add_node("critic", critic)
builder.add_edge(START, "writer")
builder.add_edge("writer", "critic")
graph = builder.compile()

graph.invoke({"facts": "Order #42 shipped on Monday. Delivery takes 3-5 business days. No discounts apply.",
              "question": "Where is my order #42 and do I get anything for the wait?",
              "draft": "", "critique": "", "revisions": 0})