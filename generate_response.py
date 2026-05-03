from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Step 5: LLM and chain setup
def generate_response(context,question):
    llm = ChatOpenAI(model="gpt-4o-mini",temperature=0)

    template = """You are a knowledgeable AI assistant. Use ONLY the following context 
    to answer the question. If you don't know the answer, say this question is out of my thinking capacity.

    Context: {context}

    Question: {question}
    """

    prompt = ChatPromptTemplate.from_template(template)
    
    rag_chain = prompt | llm

    response = rag_chain.invoke({
        "context":context,
        "question":question
    })
    
    return response.content