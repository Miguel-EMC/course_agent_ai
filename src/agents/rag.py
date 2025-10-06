from langgraph.graph import MessagesState
from langchain_aws import ChatBedrock
import random
import os
from langchain_aws import AmazonKnowledgeBasesRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


anthropic_llm = ChatBedrock(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    region_name="us-east-1",
    temperature=0
)

retriever = AmazonKnowledgeBasesRetriever(
    knowledge_base_id=os.getenv("BEDROCK_KNOWLEDGE_BASE_ID"),
    # retrieval_config={"vectorSearchConfiguration": {"numberOfResults": 3}},
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

prompt = ChatPromptTemplate.from_template(
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | anthropic_llm
)

# response = rag_chain.invoke("What job positions are available at Lateral?")
# response.pretty_print()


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
  last_message = history[-1]

  # Extract text from message
  question = last_message.content if hasattr(last_message, 'content') else str(last_message)

  # Handle if content is a list (multimodal messages)
  if isinstance(question, list):
    # Extract text from list of content blocks
    question = " ".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in question])

  # Use RAG chain to get response
  response = rag_chain.invoke(question)
  new_state["messages"] = [response]
  print(new_state)
  return new_state

from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("node_1", node_1)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)


agent = builder.compile()
