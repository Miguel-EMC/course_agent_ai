from langgraph.graph import MessagesState
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_aws import ChatBedrock,ChatBedrockConverse
import random

anthropic_llm = ChatBedrock(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    region_name="us-east-1",
    temperature=0
)


class State(MessagesState):
  customer_name: str
  my_age: int

def node_1(state: State) -> State:
  new_state: State = {}
  if state.get("customer_name", None) is None:
    new_state["customer_name"] = "Miguel"
  else:
    new_state["customer_name"] = state["customer_name"]
    new_state["my_age"] = random.randint(20, 50)

  history = state["messages"]
  ai_message = anthropic_llm.invoke(history)
  new_state["messages"] = [ai_message]
  print(new_state)
  return new_state

from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("node_1", node_1)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)


agent = builder.compile()
