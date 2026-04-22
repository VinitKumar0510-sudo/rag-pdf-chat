import streamlit as st
from chat import ask
from ingest import load_pdf, chunk_text, build_index, save_index
from retriever import load_index
import os
import tempfile

st.title("Chat with your PDF")
st.caption("Powered by Ollama + FAISS + sentence-transformers")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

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
            with st.expander(f"Sources ({len(sources)} chunks)"):
                for i, s in enumerate(sources):
                    st.markdown(f"**Chunk {i+1}:** {s[:300]}...")
        st.session_state.messages.append({"role": "assistant", "content": answer})
