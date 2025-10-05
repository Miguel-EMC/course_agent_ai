from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0",
    tools=[get_weather],
    prompt="You are a helpful assistant",
)
