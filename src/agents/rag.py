from langgraph.graph import MessagesState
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

# response = rag_chain.invoke("What job positions are available at Lateral?")
# response.pretty_print()










