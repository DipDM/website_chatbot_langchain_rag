from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# step 3 : create embeddings

def create_embeddings(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Step 4 : store vectore embeddings 

    vector_store = FAISS.from_documents(chunks,embeddings)
    vector_store.save_local("./faiss_store")

    retriever = vector_store.as_retriever(search_kwargs={"k":4})

    return retriever

