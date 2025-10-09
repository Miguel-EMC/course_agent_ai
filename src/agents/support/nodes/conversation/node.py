
from langgraph.graph import MessagesState
from langchain_aws import ChatBedrock
import random
import os
from langchain_aws import AmazonKnowledgeBasesRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

class State(MessagesState):
  customer_name: str
  phone: str
  email: str
  tone: str
  sentiment: str
  my_age: str


anthropic_llm = ChatBedrock(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    region_name="us-east-1",
    temperature=0
)

retriever = AmazonKnowledgeBasesRetriever(
    knowledge_base_id=os.getenv("BEDROCK_KNOWLEDGE_BASE_ID"),
    # retrieval_config={"vectorSearchConfiguration": {"numberOfResults": 3}},
)
prompt = ChatPromptTemplate.from_template(
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | anthropic_llm
)


def conversation(state: State) -> State:
  new_state: State = {}
  system_message = "You are a helpful customer service assistant. Your name is Clara. You are talking to a customer named {customer_name}. You are {my_age} years old. Be friendly and professional."
  history = state["messages"]
  last_message = history[-1]
  question = last_message.content if hasattr(last_message, 'content') else str(last_message)
  if isinstance(question, list):
    question = " ".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in question])

  # Use RAG chain to get response - pass just the question string
  ai_message = rag_chain.invoke(question)
  new_state["messages"] = [ai_message]
  print(new_state)
  return new_state
