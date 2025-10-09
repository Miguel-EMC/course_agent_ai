from langgraph.graph import MessagesState, StateGraph, START, END
from langchain_aws import ChatBedrock
import random
import os
from langchain_aws import AmazonKnowledgeBasesRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from agents.support.nodes.conversation.prompt import prompt_template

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
    prompt_template
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | anthropic_llm
)


def rag_node(state: MessagesState) -> MessagesState:
    """Node that processes messages using RAG."""
    # Get the last message as the question
    messages = state["messages"]
    last_message = messages[-1]
    question = last_message.content

    # Invoke the RAG chain
    response = rag_chain.invoke(question)

    # Return the response as a new message
    return {"messages": [response]}


# Build the graph
builder = StateGraph(MessagesState)
builder.add_node("rag_node", rag_node)
builder.add_edge(START, "rag_node")
builder.add_edge("rag_node", END)

# Compile the agent
agent = builder.compile()

# response = rag_chain.invoke("What job positions are available at Lateral?")
# response.pretty_print()










