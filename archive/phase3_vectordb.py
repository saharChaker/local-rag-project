# phase3_vectordb.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

def build_database():
    # 1. LOAD: Read the PDF
    print("Loading PDF...")
    loader = PyPDFLoader("apollo11.pdf")
    pages = loader.load()

    # 2. CHUNK: Split the document into smaller blocks
    print("Chunking text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks.")

    # 3. EMBED & STORE: Initialize the embedding model and save to ChromaDB
    print("Initializing embedding model...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print("Building and saving Vector Database...")
    # Creates a local folder named 'chroma_db' to store vectors permanently
    db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory="./chroma_db"
    )
    print("Database built successfully!")

    # 4. SEARCH: Test Cosine Similarity search
    question = "Who stayed in orbit while the others landed?"
    print(f"\nSearching database for: '{question}'")
    
    # k=2 returns the top 2 closest matching chunks
    results = db.similarity_search(question, k=2) 
    
    print("\n--- Top Search Result Found ---")
    print(results[0].page_content)

if __name__ == "__main__":
    build_database()