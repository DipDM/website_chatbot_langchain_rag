from fastapi import FastAPI
from pydantic import BaseModel
from loader import url_load,create_chunks
from store import create_embeddings
from generate_response import generate_response
from retriever import get_retriever

app = FastAPI()
retriever = get_retriever()

@app.get("/url")
def read_item():
    # 1: url data loaded

    docs = url_load()

    # 2:  data chunking
    chunks = create_chunks(docs)

    # 3: create embeddings and store vector embeddings

    embeds = create_embeddings(chunks)
    return {"URL": f"done with chunks -{embeds}"}


@app.post("/askme")
def ask_me(query:str):
    
    docs = retriever.invoke(query)

    # Convert docs to text context
    context = "\n\n".join([doc.page_content for doc in docs])
    answer = generate_response(context,query)
    return {"message":f"{answer}"}