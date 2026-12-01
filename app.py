# app.py
import os
import re
import json
import uuid
import random
import tempfile
from datetime import datetime
import streamlit as st
import ollama
import chromadb
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. PAGE SETUP
st.set_page_config(page_title="Chat with Your Library (Local RAG)", page_icon="📚", layout="centered")
st.title("📚 Chat with Your Library")
st.caption("100% Local RAG • Multi-Format • Persistent Sessions • Study Tools")

CHROMA_DIR = "./chroma_db"
REGISTRY_FILE = os.path.join(CHROMA_DIR, "books_registry.json")
SESSIONS_FILE = os.path.join(CHROMA_DIR, "chat_sessions.json")
EMBED_MODEL = "nomic-embed-text"

os.makedirs(CHROMA_DIR, exist_ok=True)

# 2. REGISTRY & MULTI-SESSION CHAT HELPERS
def load_registry():
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_registry(registry):
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

def load_all_sessions():
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_all_sessions(all_sessions):
    with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_sessions, f, indent=2, ensure_ascii=False)

def get_book_sessions(book_title):
    if not book_title:
        return {}
    return load_all_sessions().get(book_title, {})

def create_new_session(book_title, initial_title="New Chat"):
    all_sessions = load_all_sessions()
    all_sessions.setdefault(book_title, {})
    session_id = str(uuid.uuid4())[:8]
    all_sessions[book_title][session_id] = {
        "title": initial_title,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": []
    }
    save_all_sessions(all_sessions)
    return session_id

def rename_session(book_title, session_id, new_title):
    all_sessions = load_all_sessions()
    if book_title in all_sessions and session_id in all_sessions[book_title]:
        all_sessions[book_title][session_id]["title"] = new_title.strip()
        save_all_sessions(all_sessions)

def save_session_messages(book_title, session_id, messages):
    if not book_title or not session_id:
        return
    all_sessions = load_all_sessions()
    all_sessions.setdefault(book_title, {})
    existing = all_sessions[book_title].get(session_id, {})

    title = existing.get("title", "New Chat")
    if title == "New Chat" and messages:
        for msg in messages:
            if msg["role"] == "user":
                clean_title = msg["content"].strip().replace("\n", " ")
                title = (clean_title[:32] + "...") if len(clean_title) > 32 else clean_title
                break

    all_sessions[book_title][session_id] = {
        "title": title,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": messages
    }
    save_all_sessions(all_sessions)

def delete_session(book_title, session_id):
    all_sessions = load_all_sessions()
    if book_title in all_sessions and session_id in all_sessions[book_title]:
        del all_sessions[book_title][session_id]
        save_all_sessions(all_sessions)

def delete_all_book_sessions(book_title):
    all_sessions = load_all_sessions()
    if book_title in all_sessions:
        del all_sessions[book_title]
        save_all_sessions(all_sessions)

def search_all_chat_sessions(keyword):
    """Searches message text & titles across every saved book and session."""
    kw = keyword.strip().lower()
    if not kw:
        return []
    matches = []
    all_sessions = load_all_sessions()
    for book_title, sessions in all_sessions.items():
        for sid, s_info in sessions.items():
            title_match = kw in s_info.get("title", "").lower()
            body_match = any(kw in m.get("content", "").lower() for m in s_info.get("messages", []))
            if title_match or body_match:
                matches.append({
                    "book": book_title,
                    "session_id": sid,
                    "title": s_info.get("title", "Chat"),
                    "updated_at": s_info.get("updated_at", "")
                })
    return matches

def make_collection_name(filename):
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", os.path.splitext(filename)[0])
    clean = re.sub(r"_+", "_", clean).strip("_")
    return f"book_{clean[:50]}" if clean else "book_default"

# 3. INITIALIZE SESSION STATE
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "current_book" not in st.session_state:
    st.session_state.current_book = None
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None
if "pending_study_task" not in st.session_state:
    st.session_state.pending_study_task = None
if "renaming_session_id" not in st.session_state:
    st.session_state.renaming_session_id = None

# 4. MULTI-FORMAT DOCUMENT EXTRACTOR (.pdf, .epub, .docx, .txt)
def extract_documents(tmp_path, original_filename):
    ext = os.path.splitext(original_filename)[1].lower()
    docs = []

    if ext == ".pdf":
        reader = PdfReader(tmp_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": original_filename, "location": f"Page {i + 1}"}
                ))

    elif ext == ".epub":
        book = epub.read_epub(tmp_path)
        chapter_num = 0
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            soup = BeautifulSoup(item.get_content(), "html.parser")
            text = soup.get_text(separator="\n").strip()
            if len(text) > 150:
                chapter_num += 1
                docs.append(Document(
                    page_content=text,
                    metadata={"source": original_filename, "location": f"Section {chapter_num}"}
                ))

    elif ext == ".docx":
        doc = DocxDocument(tmp_path)
        full_text = "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        if full_text.strip():
            docs.append(Document(
                page_content=full_text,
                metadata={"source": original_filename, "location": "Document"}
            ))

    elif ext == ".txt":
        with open(tmp_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": original_filename, "location": "Text File"}
            ))

    return docs

# 5. INDEXING & LOADING HELPERS
def index_new_file(uploaded_file):
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        raw_docs = extract_documents(tmp_path, uploaded_file.name)
        if not raw_docs:
            return None, 0, 0

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1100,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(raw_docs)
        embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        col_name = make_collection_name(uploaded_file.name)

        client = chromadb.PersistentClient(path=CHROMA_DIR)
        if col_name in [c.name for c in client.list_collections()]:
            client.delete_collection(col_name)

        progress_bar = st.progress(0, text="Embedding chunks...")
        batch_size = 50
        db = None

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            if db is None:
                db = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    collection_name=col_name,
                    persist_directory=CHROMA_DIR
                )
            else:
                db.add_documents(batch)
            progress = min((i + batch_size) / len(chunks), 1.0)
            progress_bar.progress(progress, text=f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

        progress_bar.empty()

        registry = load_registry()
        registry[uploaded_file.name] = {
            "collection_name": col_name,
            "sections": len(raw_docs),
            "chunks": len(chunks)
        }
        save_registry(registry)

        return db, len(raw_docs), len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def load_saved_book(collection_name):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

def activate_book_session(book_title, collection_name, target_session_id=None):
    st.session_state.vector_db = load_saved_book(collection_name)
    st.session_state.current_book = book_title
    sessions = get_book_sessions(book_title)
    if target_session_id and target_session_id in sessions:
        st.session_state.current_session_id = target_session_id
        st.session_state.chat_history = sessions[target_session_id].get("messages", [])
    elif sessions:
        latest_sid = sorted(sessions.keys(), key=lambda k: sessions[k].get("updated_at", ""), reverse=True)[0]
        st.session_state.current_session_id = latest_sid
        st.session_state.chat_history = sessions[latest_sid].get("messages", [])
    else:
        new_sid = create_new_session(book_title)
        st.session_state.current_session_id = new_sid
        st.session_state.chat_history = []

# 6. STUDY TOOLS & MARKDOWN EXPORT HELPERS
def sample_book_chunks(vector_db, num_samples=6):
    raw_data = vector_db.get(include=["documents", "metadatas"])
    docs = raw_data.get("documents", [])
    metas = raw_data.get("metadatas", [])
    if not docs:
        return []

    total = len(docs)
    if total <= num_samples:
        indices = list(range(total))
    else:
        step = total // num_samples
        indices = [
            min(i * step + random.randint(0, max(0, step - 1)), total - 1)
            for i in range(num_samples)
        ]

    sampled = []
    for idx in indices:
        meta = metas[idx] or {}
        sampled.append(Document(page_content=docs[idx], metadata=meta))
    return sampled

def build_markdown_export(book_title, session_title, chat_history):
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# 📚 {book_title}",
        f"## 💬 {session_title}",
        f"*Exported on {date_str}*",
        "",
        "---",
        ""
    ]
    for msg in chat_history:
        if msg["role"] == "user":
            lines.append(f"### ❓ {msg['content']}")
            lines.append("")
        else:
            lines.append(msg["content"])
            lines.append("")
            lines.append("---")
            lines.append("")
    return "\n".join(lines)

# 7. QUERY REWRITER
def rewrite_followup_query(user_prompt, chat_history, model_name):
    if len(chat_history) < 2:
        return user_prompt

    last_user = chat_history[-2]["content"]
    last_ai = chat_history[-1]["content"][:350]

    rewrite_prompt = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's follow-up question into a standalone search query by replacing "
                "pronouns (he, she, it, they, that, those) with the specific names or concepts from "
                "the previous turn. If the question is already standalone, return it unchanged. "
                "Output ONLY the final search query, nothing else."
            )
        },
        {
            "role": "user",
            "content": f"Previous Q: {last_user}\nPrevious A: {last_ai}\nFollow-up Q: {user_prompt}"
        }
    ]

    resp = ollama.chat(
        model=model_name,
        messages=rewrite_prompt,
        keep_alive="30m",
        options={"num_ctx": 1024, "temperature": 0.0}
    )
    rewritten = resp["message"]["content"].strip().strip('"')
    return rewritten if rewritten else user_prompt

# 8. STREAMING RESPONSE HELPER
def stream_ollama_response(messages, model_name):
    stream = ollama.chat(
        model=model_name,
        messages=messages,
        stream=True,
        keep_alive="30m",
        options={"num_ctx": 3584, "temperature": 0.1}
    )
    for chunk in stream:
        yield chunk["message"]["content"]

# Auto-load first saved book & its latest chat session on fresh startup
registry = load_registry()
saved_titles = list(registry.keys())
if st.session_state.vector_db is None and saved_titles:
    first_book = saved_titles[0]
    activate_book_session(first_book, registry[first_book]["collection_name"])

# Helper callback so picking a book in the dropdown switches everything immediately
def on_book_select_change():
    chosen = st.session_state.book_selector_widget
    if chosen and chosen in registry and st.session_state.current_book != chosen:
        st.session_state.renaming_session_id = None
        activate_book_session(chosen, registry[chosen]["collection_name"])

# 9. SIDEBAR: Global Chat Search, ChatGPT-Style Threads, Study Tools, Settings & Library
with st.sidebar:
    # --- GLOBAL SEARCH ACROSS ALL PAST CHATS ---
    chat_search_query = st.text_input("🔎 Search All Past Chats", placeholder="Type a keyword...")
    if chat_search_query.strip():
        found_chats = search_all_chat_sessions(chat_search_query)
        if found_chats:
            st.caption(f"Found {len(found_chats)} matching thread(s):")
            for item in found_chats:
                btn_text = f"📄 {item['title']} ({item['book'][:16]}...)"
                if st.button(btn_text, key=f"search_hit_{item['book']}_{item['session_id']}", use_container_width=True):
                    if item["book"] in registry:
                        activate_book_session(
                            item["book"],
                            registry[item["book"]]["collection_name"],
                            target_session_id=item["session_id"]
                        )
                        st.rerun()
        else:
            st.caption("No matching chats found.")
        st.divider()

    # --- CHATGPT-STYLE CHAT THREADS FOR ACTIVE BOOK ---
    if st.session_state.current_book:
        if st.button("➕ New Chat", type="primary", use_container_width=True):
            new_sid = create_new_session(st.session_state.current_book)
            st.session_state.current_session_id = new_sid
            st.session_state.chat_history = []
            st.session_state.renaming_session_id = None
            st.rerun()

        st.markdown(f"**💬 Chats for {st.session_state.current_book[:22]}...**")
        book_sessions = get_book_sessions(st.session_state.current_book)

        sorted_sids = sorted(
            book_sessions.keys(),
            key=lambda k: book_sessions[k].get("updated_at", ""),
            reverse=True
        )

        for sid in sorted_sids:
            s_info = book_sessions[sid]
            is_active = (sid == st.session_state.current_session_id)

            if st.session_state.renaming_session_id == sid:
                new_name = st.text_input(
                    "Rename chat",
                    value=s_info["title"],
                    key=f"rename_input_{sid}",
                    label_visibility="collapsed"
                )
                c_save, c_cancel = st.columns(2)
                with c_save:
                    if st.button("Save", key=f"save_rename_{sid}", use_container_width=True):
                        if new_name.strip():
                            rename_session(st.session_state.current_book, sid, new_name)
                        st.session_state.renaming_session_id = None
                        st.rerun()
                with c_cancel:
                    if st.button("Cancel", key=f"cancel_rename_{sid}", use_container_width=True):
                        st.session_state.renaming_session_id = None
                        st.rerun()
            else:
                label = f"🟢 {s_info['title']}" if is_active else f"💬 {s_info['title']}"
                c_chat, c_menu = st.columns([5, 1.3])
                with c_chat:
                    if st.button(
                        label,
                        key=f"select_chat_{sid}",
                        use_container_width=True,
                        type="secondary" if is_active else "tertiary"
                    ):
                        if not is_active:
                            st.session_state.current_session_id = sid
                            st.session_state.chat_history = s_info.get("messages", [])
                            st.rerun()
                with c_menu:
                    with st.popover("⋮"):
                        if st.button("✏️ Rename", key=f"edit_chat_{sid}", use_container_width=True):
                            st.session_state.renaming_session_id = sid
                            st.rerun()
                        if st.button("🗑️ Delete", key=f"del_chat_{sid}", use_container_width=True):
                            delete_session(st.session_state.current_book, sid)
                            if is_active:
                                remaining = get_book_sessions(st.session_state.current_book)
                                if remaining:
                                    next_sid = list(remaining.keys())[0]
                                    st.session_state.current_session_id = next_sid
                                    st.session_state.chat_history = remaining[next_sid].get("messages", [])
                                else:
                                    new_sid = create_new_session(st.session_state.current_book)
                                    st.session_state.current_session_id = new_sid
                                    st.session_state.chat_history = []
                            st.rerun()

        st.divider()

    # --- STUDY TOOLS & EXPORT ---
    if st.session_state.vector_db is not None and st.session_state.current_book:
        with st.expander("🎓 Study Tools & Export", expanded=False):
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                if st.button("📝 Frameworks", use_container_width=True):
                    st.session_state.pending_study_task = "frameworks"
            with col_s2:
                if st.button("🎯 5-Q Quiz", use_container_width=True):
                    st.session_state.pending_study_task = "quiz"

            if st.button("✅ Actionable Checklist", use_container_width=True):
                st.session_state.pending_study_task = "checklist"

            if st.session_state.chat_history:
                cur_sessions = get_book_sessions(st.session_state.current_book)
                cur_title = cur_sessions.get(st.session_state.current_session_id, {}).get("title", "Notes")
                md_content = build_markdown_export(
                    st.session_state.current_book,
                    cur_title,
                    st.session_state.chat_history
                )
                clean_md_name = f"{os.path.splitext(st.session_state.current_book)[0][:35]}_notes.md"
                st.download_button(
                    label="💾 Export Current Chat (.md)",
                    data=md_content,
                    file_name=clean_md_name,
                    mime="text/markdown",
                    use_container_width=True
                )

    # --- MODEL SETTINGS ---
    with st.expander("⚙️ Model Settings", expanded=False):
        model_choice = st.radio(
            "Model Mode",
            options=["llama3.2:1b", "llama3.2"],
            format_func=lambda m: "⚡ Fast (Llama 3.2 1B)" if m == "llama3.2:1b" else "🧠 Smart (Llama 3.2 3B)"
        )

    # --- SAVED LIBRARY & UPLOAD ---
    st.divider()
    st.header("📚 Saved Library")
    if saved_titles:
        default_idx = saved_titles.index(st.session_state.current_book) if st.session_state.current_book in saved_titles else 0
        selected_saved = st.selectbox(
            "Switch Book (Auto-Loads)",
            options=saved_titles,
            index=default_idx,
            key="book_selector_widget",
            on_change=on_book_select_change
        )

        if st.button("🗑️ Delete Active Book", key="del_book_btn", use_container_width=True):
            info = registry.pop(selected_saved)
            save_registry(registry)
            delete_all_book_sessions(selected_saved)
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            try:
                client.delete_collection(info["collection_name"])
            except Exception:
                pass
            if st.session_state.current_book == selected_saved:
                st.session_state.vector_db = None
                st.session_state.current_book = None
                st.session_state.current_session_id = None
                st.session_state.chat_history = []
            st.rerun()
    else:
        st.caption("No saved books yet. Upload a file below!")

    st.header("📤 Upload Book / Doc")
    uploaded_file = st.file_uploader(
        "PDF, EPUB, DOCX, TXT",
        type=["pdf", "epub", "docx", "txt"]
    )

    if uploaded_file is not None:
        if uploaded_file.name in registry and st.session_state.current_book != uploaded_file.name:
            activate_book_session(uploaded_file.name, registry[uploaded_file.name]["collection_name"])
            st.rerun()
        elif uploaded_file.name not in registry:
            with st.spinner(f"Indexing '{uploaded_file.name}'..."):
                db, num_sections, num_chunks = index_new_file(uploaded_file)
                if db is None:
                    st.error("Could not extract readable text from this file.")
                else:
                    st.session_state.vector_db = db
                    st.session_state.current_book = uploaded_file.name
                    new_sid = create_new_session(uploaded_file.name)
                    st.session_state.current_session_id = new_sid
                    st.session_state.chat_history = []
                    st.rerun()

# 10. DISPLAY PAST CHAT MESSAGES
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 11. HANDLE ONE-CLICK STUDY TOOL EXECUTION
if st.session_state.pending_study_task and st.session_state.vector_db is not None:
    task = st.session_state.pending_study_task
    st.session_state.pending_study_task = None

    task_prompts = {
        "frameworks": (
            "📝 Summarize the core frameworks and mental models from this book.",
            "Based ONLY on the sampled Excerpts below, extract the top 5 core frameworks, principles, or mental models "
            "from the book. Format each with a bold title, a 2-sentence explanation, and its citation [Book • Page/Section]."
        ),
        "quiz": (
            "🎯 Quiz me with 5 questions based on this book.",
            "Based ONLY on the sampled Excerpts below, create a 5-question active-recall quiz to test my understanding "
            "of the book. List Questions 1–5 first without answers, then add a separated '### Answer Key' section at the "
            "bottom with concise answers and citations [Book • Page/Section]."
        ),
        "checklist": (
            "✅ Generate an actionable implementation checklist from this book.",
            "Based ONLY on the sampled Excerpts below, create a practical, step-by-step action checklist of 6–8 concrete "
            "habits or behaviors a reader can apply immediately. Include citations [Book • Page/Section]."
        )
    }

    display_prompt, instruction = task_prompts[task]
    with st.chat_message("user"):
        st.markdown(display_prompt)
    st.session_state.chat_history.append({"role": "user", "content": display_prompt})
    save_session_messages(st.session_state.current_book, st.session_state.current_session_id, st.session_state.chat_history)

    sampled_docs = sample_book_chunks(st.session_state.vector_db, num_samples=6)
    formatted_chunks = [
        f"[{doc.metadata.get('source', st.session_state.current_book)} • {doc.metadata.get('location', '?')}]\n{doc.page_content}"
        for doc in sampled_docs
    ]
    context = "\n\n---\n\n".join(formatted_chunks)

    study_system_prompt = {
        "role": "system",
        "content": (
            f"{instruction}\nDo NOT use outside knowledge; rely strictly on the Excerpts below.\n\n"
            f"Excerpts:\n{context}"
        )
    }

    with st.chat_message("assistant"):
        ai_reply = st.write_stream(
            stream_ollama_response([study_system_prompt, {"role": "user", "content": display_prompt}], model_choice)
        )
        with st.expander("📖 View Sampled Excerpts Used"):
            for doc in sampled_docs:
                st.markdown(f"**{doc.metadata.get('source', '')} • {doc.metadata.get('location', '?')}**")
                st.caption(doc.page_content)
                st.divider()

    st.session_state.chat_history.append({"role": "assistant", "content": ai_reply})
    save_session_messages(st.session_state.current_book, st.session_state.current_session_id, st.session_state.chat_history)
    st.rerun()

# 12. CHAT INPUT & ACTIVE-BOOK RAG PIPELINE
if user_prompt := st.chat_input("Ask a question about your book..."):
    if st.session_state.vector_db is None:
        st.warning("Please upload a PDF, EPUB, DOCX, or TXT file in the left sidebar first!")
    else:
        with st.chat_message("user"):
            st.markdown(user_prompt)

        search_query = rewrite_followup_query(user_prompt, st.session_state.chat_history, model_choice)
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        save_session_messages(st.session_state.current_book, st.session_state.current_session_id, st.session_state.chat_history)

        results = st.session_state.vector_db.max_marginal_relevance_search(
            search_query,
            k=4,
            fetch_k=12,
            lambda_mult=0.6
        )

        formatted_chunks = []
        for doc in results:
            src = doc.metadata.get("source", st.session_state.current_book or "Book")
            loc = doc.metadata.get("location", f"Page {doc.metadata.get('page', '?')}")
            formatted_chunks.append(f"[{src} • {loc}]\n{doc.page_content}")

        context = "\n\n---\n\n".join(formatted_chunks)

        system_prompt = {
            "role": "system",
            "content": (
                "You are a strict, factual library assistant. Answer ONLY using facts explicitly written "
                "in the Excerpts below. Cite the book title and page/section (e.g., [Atomic Habits • Page 42]). "
                "CRITICAL RULES:\n"
                "1. Do NOT use outside knowledge about real-world people, dates, or books.\n"
                "2. If the user asks about a topic, word, or concept that does NOT appear in the Excerpts, "
                "reply ONLY with: 'I cannot find that information in the book.'\n\n"
                f"Excerpts:\n{context}"
            )
        }

        with st.chat_message("assistant"):
            if search_query.lower() != user_prompt.lower():
                st.caption(f"🔍 *Searched for:* `{search_query}`")

            recent_history = st.session_state.chat_history[-2:]
            messages_to_send = [system_prompt] + recent_history

            ai_reply = st.write_stream(stream_ollama_response(messages_to_send, model_choice))

            with st.expander("📖 View Retrieved Excerpts"):
                for doc in results:
                    src = doc.metadata.get("source", st.session_state.current_book or "Book")
                    loc = doc.metadata.get("location", f"Page {doc.metadata.get('page', '?')}")
                    st.markdown(f"**{src} • {loc}**")
                    st.caption(doc.page_content)
                    st.divider()

        st.session_state.chat_history.append({"role": "assistant", "content": ai_reply})
        save_session_messages(st.session_state.current_book, st.session_state.current_session_id, st.session_state.chat_history)
        st.rerun()