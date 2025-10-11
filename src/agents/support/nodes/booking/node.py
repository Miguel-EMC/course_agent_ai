from langchain.agents.react_agent import create_agent
from langchain_aws import ChatBedrock
from src.agents.support.nodes.booking.tools import tools
from src.agents.support.nodes.booking.prompt import template, today

# Create the LLM
llm = ChatBedrock(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    region_name="us-east-1",
    temperature=0
)

# Create the agent using the new API
booking_node = create_agent(
    model=llm,
    tools=tools,
    prompt=template.format(today=today)
)
