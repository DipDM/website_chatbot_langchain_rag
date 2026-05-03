from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Step 1 : load data and perform filtering and enhancing operations.

def url_load():
    loader = WebBaseLoader(web_path="https://dipeshm.vercel.app/")
    docs = loader.load()
    # print(docs)
    return docs

# Step 2 : now Create chunks , chunking process

def create_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=300)
    chunks = splitter.split_documents(docs)
    # print(chunks)
    return chunks