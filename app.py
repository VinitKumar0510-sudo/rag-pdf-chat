import streamlit as st
from chat import ask
from ingest import load_pdf, chunk_text, build_index, save_index
from retriever import load_index
import os
import tempfile

st.set_page_config(
    page_title="PDF Chat",
    page_icon="📄",
    layout="wide",
)

st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stChatMessage { border-radius: 12px; padding: 8px; }
    .pdf-info {
        background: #1e2130;
        border-left: 4px solid #4f8bf9;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 16px;
    }
    .chunk-box {
        background: #1e2130;
        border-radius: 8px;
        padding: 10px;
        margin: 6px 0;
        font-size: 0.85em;
        color: #aaa;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/pdf.png", width=60)
    st.title("PDF Chat")
    st.caption("Powered by Ollama + FAISS")
    st.divider()

    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if st.session_state.get("indexed_file"):
        st.success("PDF indexed and ready")
        if st.button("Clear & Upload New PDF"):
            st.session_state.indexed_file = None
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.caption("Built with sentence-transformers + llama3.2:3b")

# Main area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Chat")

    if uploaded_file:
        file_id = uploaded_file.name + str(uploaded_file.size)
        if st.session_state.get("indexed_file") != file_id:
            with st.spinner("Reading and indexing PDF..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                    f.write(uploaded_file.read())
                    tmp_path = f.name
                text = load_pdf(tmp_path)
                chunks = chunk_text(text)
                index, _ = build_index(chunks)
                save_index(index, chunks)
            st.session_state.indexed_file = file_id
            st.session_state.messages = []
            st.session_state.chunk_count = len(chunks)
            st.success(f"Indexed {len(chunks)} chunks!")

        index, chunks = load_index()

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        query = st.chat_input("Ask a question about your PDF...")
        if query:
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.write(query)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, sources = ask(query, index, chunks)
                st.write(answer)
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })
            st.rerun()
    else:
        st.info("Upload a PDF in the sidebar to get started.")

with col2:
    st.header("Sources")
    if st.session_state.get("messages"):
        last_msg = next(
            (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"),
            None
        )
        if last_msg and last_msg.get("sources"):
            for i, s in enumerate(last_msg["sources"]):
                st.markdown(f"""
                <div class="chunk-box">
                <b>Chunk {i+1}</b><br>{s[:300]}...
                </div>
                """, unsafe_allow_html=True)
    else:
        st.caption("Source chunks will appear here after your first question.")

    if st.session_state.get("chunk_count"):
        st.divider()
        st.metric("Total Chunks", st.session_state.chunk_count)
        st.metric("Messages", len(st.session_state.get("messages", [])))
