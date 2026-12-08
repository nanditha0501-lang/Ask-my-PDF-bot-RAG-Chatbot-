from __future__ import annotations

import hashlib
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from rag_engine import answer_question, build_faiss_index, load_pdfs

load_dotenv()

st.set_page_config(
    page_title="Ask My PDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1100px; padding-top: 2rem; }
    [data-testid="stChatMessage"] { border: 1px solid rgba(128, 128, 128, .18); }
    .hero-caption { color: #788396; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📚 Ask My PDF")
st.markdown(
    '<p class="hero-caption">Ask grounded questions across your documents. '
    "Answers include page-level sources.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Your workspace")
    domain = st.selectbox(
        "How should answers be tailored?",
        ("Enterprise", "Legal", "Education"),
        help="This changes the tone, not the documents used as evidence.",
    )
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Used for embeddings and answers. It is not saved by this app.",
    )
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Files are indexed in memory for this session.",
    )
    st.caption("PDF content is sent to OpenAI to create embeddings and answers.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_fingerprint" not in st.session_state:
    st.session_state.index_fingerprint = None

vector_store: Any | None = None
if uploaded_files:
    file_payloads = [(file.name, file.getvalue()) for file in uploaded_files]
    fingerprint_hash = hashlib.sha256()
    for filename, content in file_payloads:
        fingerprint_hash.update(filename.encode("utf-8"))
        fingerprint_hash.update(content)
    fingerprint = fingerprint_hash.hexdigest()

    if not api_key:
        st.info("Add an OpenAI API key in the sidebar to index your PDFs.")
        st.session_state.pop("vector_store", None)
        st.session_state.index_fingerprint = None
    else:
        if st.session_state.index_fingerprint != fingerprint:
            try:
                with st.spinner("Reading PDFs and building your searchable index..."):
                    documents = load_pdfs(file_payloads)
                    st.session_state.vector_store = build_faiss_index(
                        documents,
                        api_key,
                        embedding_model=os.getenv(
                            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
                        ),
                    )
                    st.session_state.index_fingerprint = fingerprint
                    st.session_state.messages = []
            except Exception as error:
                st.session_state.pop("vector_store", None)
                st.session_state.index_fingerprint = None
                st.error(f"Could not index the uploaded PDFs: {error}")
        vector_store = st.session_state.get("vector_store")
else:
    st.session_state.pop("vector_store", None)
    st.session_state.index_fingerprint = None
    st.session_state.messages = []
    st.info("Upload one or more PDFs in the sidebar to get started.")

if vector_store is not None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")

    question = st.chat_input("Ask a question about your documents")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        prior_messages = st.session_state.messages[:-1]
        history = [
            (prior_messages[index]["content"], prior_messages[index + 1]["content"])
            for index in range(0, len(prior_messages) - 1, 2)
            if prior_messages[index]["role"] == "user"
            and prior_messages[index + 1]["role"] == "assistant"
        ][-3:]
        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching your documents..."):
                    response, source_documents = answer_question(
                        vector_store=vector_store,
                        question=question,
                        domain=domain,
                        api_key=api_key,
                        history=history,
                        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                    )
                st.markdown(response)
                sources = sorted(
                    {
                        f"{document.metadata.get('source', 'Unknown document')} "
                        f"(page {int(document.metadata.get('page', 0)) + 1})"
                        for document in source_documents
                    }
                )
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.markdown(f"- {source}")
            st.session_state.messages.append(
                {"role": "assistant", "content": response, "sources": sources}
            )
        except Exception as error:
            st.error(f"Could not answer the question: {error}")
