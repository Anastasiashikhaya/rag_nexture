import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings  # <--- FREE
from langchain_ollama import ChatOllama                  # <--- FREE
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# CREDENTIALS
# ==========================================
# We only need the Pinecone key for the database
os.environ["PINECONE_API_KEY"] = "pcsk_64hUvF_B357tPfwyQQVDTtUN7ke4erkPC4wYDqRiSscZqktViL8w8MurUPjswuE9swZMAo"
INDEX_NAME = "free-rag-index" 

def run_rag_pipeline(file_path, query):
    print(f"--- 1. Loading data from {file_path} ---")
    loader = TextLoader(file_path)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    print("--- 2. Generating FREE Local Embeddings (HuggingFace) ---")
    # This runs on your CPU, it doesn't call OpenAI!
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME
    )

    print("--- 3. Querying Local Llama (Ollama) ---")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    # This uses the Llama 3.2 model you just 'pulled'
    llm = ChatOllama(model="llama3.2:1b", temperature=0)

    template = """
    Answer the question based only on the following context:
    {context}
    
    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain.invoke(query)

if __name__ == "__main__":
    file_name = "data.txt"
    
    if not os.path.exists(file_name):
        with open(file_name, "w") as f:
            f.write("Nexture Digital is an AI tech company specializing in RAG systems.")
            
    try:
        result = run_rag_pipeline(file_name, "What does Nexture Digital specialize in?")
        print(f"\n✅ SUCCESS! Local AI Response:\n{result}")
    except Exception as e:
        print(f"\n❌ Error: {e}")