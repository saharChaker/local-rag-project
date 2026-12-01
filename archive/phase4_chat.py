# phase4_chat.py
import ollama
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

def start_chat():
    print("Loading your saved database...")
    
    # 1. CONNECT TO DB: Load the existing chroma_db folder from Phase 3
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(
        persist_directory="./chroma_db", 
        embedding_function=embeddings
    )
    
    # 2. INITIALIZE MEMORY: Stores the running conversation
    chat_history = []

    print("\nSystem Ready! Ask questions about your PDF (type 'quit' to exit).")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.strip().lower() == "quit":
            break
        if not user_input.strip():
            continue
            
        # 3. RETRIEVE: Find the top 3 chunks matching the user's question
        results = db.similarity_search(user_input, k=3)
        context = "\n\n---\n\n".join([doc.page_content for doc in results])
            
        # 4. SYSTEM PROMPT: Inject book context without bloating chat_history
        system_prompt = {
            "role": "system",
            "content": (
                "You are a helpful assistant answering questions about a book. "
                "Answer the user's question based ONLY on the context provided below. "
                "If the answer is not in the context, say 'I cannot find that in the book.'\n\n"
                f"Context:\n{context}"
            )
        }
        
        # 5. UPDATE MEMORY & GENERATE: Add user message, send full history + context
        chat_history.append({"role": "user", "content": user_input})
        messages_to_send = [system_prompt] + chat_history
        
        response = ollama.chat(model="llama3.2", messages=messages_to_send)
        ai_reply = response["message"]["content"]
        
        print(f"\nAI: {ai_reply}")
        
        # 6. SAVE AI REPLY: Keep assistant response in memory for follow-up questions
        chat_history.append({"role": "assistant", "content": ai_reply})

if __name__ == "__main__":
    start_chat()