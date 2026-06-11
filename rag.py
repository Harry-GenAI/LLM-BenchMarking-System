from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from llm_factory import call_llm
from dotenv import load_dotenv

load_dotenv()

def build_ragpp(docs, model_name):
    # Embedding model
    embds = OpenAIEmbeddings(model="text-embedding-3-small")

    # Chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = splitter.split_documents(docs) 

    # Vector database
    vdb = FAISS.from_documents(
        documents=chunks,
        embedding=embds
    )
    
    # Retriever
    retriever = vdb.as_retriever(
        search_kwargs={"k":3}
    )

    #llm
    llm = call_llm(model_name)


    # QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain, len(chunks)
