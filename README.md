# 📚 Chat with Your Library (100% Local RAG)

A fast, privacy-first local Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **Ollama**, **LangChain**, and **ChromaDB**. Chat with long books and documents offline, manage multiple ChatGPT-style conversation threads per book, generate quizzes/summaries, and export study notes to Markdown.

## ✨ Features
- **100% Local & Private:** Runs entirely on your machine via Ollama—no API keys or cloud uploads required.
- **Multi-Format Ingestion:** Supports `.pdf`, `.epub`, `.docx`, and `.txt` files with batched progress indexing.
- **Persistent Book Library:** Automatically saves vector embeddings to disk so indexed books load in 0 seconds on future startups.
- **ChatGPT-Style Session Management:** Create, rename (`✏️`), search (`🔎`), delete (`🗑️`), and switch between multiple saved chat threads per book.
- **Smart Follow-Up Retrieval:** Rewrites pronoun-based follow-up questions into standalone search queries and uses Maximal Marginal Relevance (MMR) for cross-chapter synthesis.
- **Cross-Book Search:** Query inside a single active book or across every book in your saved library simultaneously.
- **One-Click Study Tools & Export:** Generate Core Frameworks, 5-Question Quizzes (with Answer Keys), Actionable Checklists, and export any chat as a formatted `.md` file.
- **Live Model Switcher:** Toggle on the fly between **Fast (`llama3.2:1b`)** for CPU speed and **Smart (`llama3.2`)** for deeper reasoning.

## 🛠️ Prerequisites
1. Install **[Ollama](https://ollama.com/)**.
2. Pull the required local models in your terminal:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2:1b
   ollama pull llama3.2