from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class State(TypedDict):
    code: str

def security_review(state: State) -> State:
    return state

def maintainability_review(state: State) -> State:
    return state

def aggregator(state: State) -> State:
    return state

builder = StateGraph(State)

builder.add_node('security_review', security_review)
builder.add_node('maintainability_review', maintainability_review)
builder.add_node('aggregator', aggregator)

builder.add_edge(START, 'security_review')
builder.add_edge(START, 'maintainability_review')
builder.add_edge("security_review", "aggregator")
builder.add_edge("maintainability_review", "aggregator")
builder.add_edge('aggregator', END)
agent = builder.compile()
