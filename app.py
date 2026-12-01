# app.py
import os
import shutil
import tempfile
import streamlit as st
import ollama
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. PAGE SETUP
st.set_page_config(page_title="Chat with Your Book (CPU-Fast RAG)", page_icon="📚", layout="centered")
st.title("📚 Chat with Your Book")
st.caption("100% Local RAG • Llama 3.2 (1B) • Nomic Embeddings • ChromaDB")

CHROMA_DIR = "./chroma_db"
MODEL_NAME = "llama3.2:1b"  # Run `ollama pull llama3.2:1b` in terminal for 2.5x faster CPU speed

# 2. INITIALIZE SESSION MEMORY
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "current_book" not in st.session_state:
    st.session_state.current_book = None

# 3. HELPER FUNCTION: Process long PDFs cleanly
def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        reader = PdfReader(tmp_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Document(page_content=text, metadata={"page": i + 1}))

        # 1100 chars keeps concepts intact while cutting CPU prompt-reading time
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1100,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(pages)

        embeddings = OllamaEmbeddings(model="nomic-embed-text")

        if st.session_state.vector_db is not None:
            st.session_state.vector_db.delete_collection()
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)

        progress_bar = st.progress(0, text="Embedding book chunks...")
        batch_size = 50
        db = None

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            if db is None:
                db = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    collection_name="active_book",
                    persist_directory=CHROMA_DIR
                )
            else:
                db.add_documents(batch)
            progress = min((i + batch_size) / len(chunks), 1.0)
            progress_bar.progress(progress, text=f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

        progress_bar.empty()
        return db, len(pages), len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# 4. HELPER FUNCTION: Stream responses live from Ollama
def stream_ollama_response(messages):
    stream = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
        keep_alive="30m",
        options={
            "num_ctx": 3072,    # Sized to fit 4 chunks + prompt without wasted CPU overhead
            "temperature": 0.1  # Low temperature prevents creative hallucinations (like the pizza!)
        }
    )
    for chunk in stream:
        yield chunk["message"]["content"]

# 5. SIDEBAR: Book Upload & Controls
with st.sidebar:
    st.header("1. Upload Your Book")
    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_pdf is not None:
        if st.session_state.current_book != uploaded_pdf.name:
            with st.spinner(f"Processing '{uploaded_pdf.name}'..."):
                db, num_pages, num_chunks = process_pdf(uploaded_pdf)
                st.session_state.vector_db = db
                st.session_state.current_book = uploaded_pdf.name
                st.session_state.chat_history = []
            st.success(f"Indexed {num_pages} pages ({num_chunks} chunks)!")

    if st.session_state.current_book:
        st.info(f"**Active Book:** {st.session_state.current_book}")
        if st.button("Clear Conversation Memory"):
            st.session_state.chat_history = []
            st.rerun()

# 6. DISPLAY PAST CHAT MESSAGES
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 7. CHAT INPUT & STREAMING RAG PIPELINE
if user_prompt := st.chat_input("Ask a question about your book..."):
    if st.session_state.vector_db is None:
        st.warning("Please upload a PDF book in the left sidebar first!")
    else:
        with st.chat_message("user"):
            st.markdown(user_prompt)
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})

        results = st.session_state.vector_db.max_marginal_relevance_search(
            user_prompt,
            k=4,
            fetch_k=12,
            lambda_mult=0.6
        )

        formatted_chunks = [
            f"[Page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in results
        ]
        context = "\n\n---\n\n".join(formatted_chunks)

        system_prompt = {
            "role": "system",
            "content": (
                "You are a strict, factual book assistant. Answer ONLY using facts explicitly written "
                "in the Book Excerpts below. Cite page numbers (e.g., [Page 42]). "
                "CRITICAL RULE: If the user asks about a topic, word, or concept that does NOT appear "
                "in the Book Excerpts (even as a joke or trick question), reply ONLY with: "
                "'I cannot find that information in the book.' Do NOT invent connections or make up examples.\n\n"
                f"Book Excerpts:\n{context}"
            )
        }

        with st.chat_message("assistant"):
            # Only pass the last 2 messages (1 previous Q&A) so old topics don't bleed into new questions
            recent_history = st.session_state.chat_history[-2:]
            messages_to_send = [system_prompt] + recent_history

            ai_reply = st.write_stream(stream_ollama_response(messages_to_send))

            with st.expander("📖 View Retrieved Excerpts"):
                for doc in results:
                    st.markdown(f"**Page {doc.metadata.get('page', '?')}**")
                    st.caption(doc.page_content)
                    st.divider()

        st.session_state.chat_history.append({"role": "assistant", "content": ai_reply})