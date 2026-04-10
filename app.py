import os
import tempfile
import streamlit as st
from pdf_processor import load_pdf, split_text
from rag import RAGApp

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄")
st.title("📄 RAG Document Q&A")
st.caption("Upload a PDF and ask questions about it.")

# Init session state
if "rag" not in st.session_state:
    st.session_state.rag = RAGApp()
if "ready" not in st.session_state:
    st.session_state.ready = False
if "messages" not in st.session_state:
    st.session_state.messages = []

# PDF Upload
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and not st.session_state.ready:
    with st.spinner("Reading and indexing document..."):
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # Process and index
        text = load_pdf(tmp_path)
        chunks = split_text(text)
        st.session_state.rag.index_chunks(chunks)
        st.session_state.ready = True
        os.unlink(tmp_path)

    st.success(f"✅ Document indexed! ({len(chunks)} chunks)")

# Chat
if st.session_state.ready:
    st.divider()

    # Show chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # User input
    if question := st.chat_input("Ask a question about the document..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = st.session_state.rag.ask(question)
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    # Clear chat button
    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()
