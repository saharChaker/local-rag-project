# 📚 Local RAG: Chat with Your Book

A 100% local, zero-cost Retrieval-Augmented Generation (RAG) web application that lets you upload any PDF book and have a multi-turn conversation about its contents.

## Tech Stack
* **LLM & Embeddings:** Ollama (`llama3.2` + `nomic-embed-text`)
* **Orchestration:** LangChain & PyPDF
* **Vector Database:** ChromaDB (Cosine Similarity retrieval)
* **Web Interface:** Streamlit

## How to Run Locally
1. Install [Ollama](https://ollama.com) and pull the required models:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text