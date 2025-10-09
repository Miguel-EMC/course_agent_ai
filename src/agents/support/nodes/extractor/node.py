from src.agents.support.state import State
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrock

anthropic_llm = ChatBedrock(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    region_name="us-east-1",
    temperature=0
)
class ContactInfo(BaseModel):
    """Contact information for a user"""
    name: str = Field( description="The user's full name")
    email: str = Field( description="The user's email address")
    phone: str = Field( description="The user's phone number")
    age: str = Field( description="The user's age")

llm_with_structured_output = anthropic_llm.with_structured_output(schema=ContactInfo)

def extractor(state: State) -> State:
  history = state["messages"]
  customer_name = state.get("customer_name", None)
  new_state: State = {}
  if customer_name is None or len(customer_name) >= 10:
    schema = llm_with_structured_output.invoke(history)
    new_state["customer_name"] = schema.name
    new_state["email"] = schema.email
    new_state["phone"] = schema.phone
    new_state["my_age"] = schema.age
  return new_state
