# app.py
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

load_dotenv()

st.set_page_config(
    page_title="Corporate Intelligence RAG",
    page_icon="📚",
    layout="wide",
)

PERSIST_DIR = "chroma_db"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

SYSTEM_PROMPT = """
You are a helpful corporate intelligence assistant.

Rules:
- Answer only from the provided context and conversation history.
- If the answer is not present in the context, say you could not find it in the uploaded documents.
- Keep answers concise, accurate, and practical.
- When useful, mention the source file names at the end.
"""

PROMPT = ChatPromptTemplate.from_template(
    """
{system_prompt}

Conversation history:
{history}

Retrieved context:
{context}

Question:
{question}

Answer:
"""
)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource
def get_llm():
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.0,
        streaming=True,
    )


def reset_vectorstore():
    pass


def load_single_file(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif suffix in {".txt", ".md"}:
            loader = TextLoader(tmp_path, encoding="utf-8")
        else:
            return []

        docs = loader.load()
        print("Loaded docs:", len(docs))
        if docs:
            print("First page preview:", docs[0].page_content[:300])
        for doc in docs:
            doc.metadata["source_file"] = uploaded_file.name
        return docs
    finally:
        os.unlink(tmp_path)


def build_vectorstore(uploaded_files):
    all_docs = []
    for file in uploaded_files:
        all_docs.extend(load_single_file(file))

    if not all_docs:
        return None, 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(all_docs)

    persist_dir = f"{PERSIST_DIR}_{uuid.uuid4().hex}"

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_dir,
        collection_name="corporate_intelligence",
    )
    return vectorstore, len(chunks)


def format_history(messages, last_n=8):
    lines = []
    for msg in messages[-last_n:]:
        role = msg["role"].capitalize()
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def format_context(docs):
    parts = []
    for d in docs:
        source = d.metadata.get("source_file", d.metadata.get("source", "unknown"))
        page = d.metadata.get("page", "NA")
        parts.append(f"[Source: {source} | Page: {page}]\n{d.page_content}")
    return "\n\n".join(parts)


def get_sources(docs):
    sources = []
    for d in docs:
        source = d.metadata.get("source_file", d.metadata.get("source", "unknown"))
        if source not in sources:
            sources.append(source)
    return sources


def answer_question(question, docs, history_text):
    context = format_context(docs)
    print("Context preview:", context[:1000])

    chain = (
        PROMPT
        | get_llm()
        | StrOutputParser()
    )

    stream = chain.stream(
        {
            "system_prompt": SYSTEM_PROMPT.strip(),
            "history": history_text.strip() if history_text else "No prior conversation.",
            "context": context.strip(),
            "question": question.strip(),
        }
    )
    return stream


st.title("📚 Agentic Multi-Document RAG Engine for Corporate Intelligence")
st.caption("Upload documents, build a vector index, and chat with them using Groq + LangChain.")

with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF/TXT/MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        build_btn = st.button("Build / Rebuild")
    with col2:
        clear_btn = st.button("Clear Chat")

    if clear_btn:
        st.session_state.messages = [
            {"role": "assistant", "content": "Upload documents and build the knowledge base to begin."}
        ]
        st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Upload documents and build the knowledge base to begin."}
        ]

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0

    if build_btn:
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            with st.spinner("Processing documents..."):
                vectorstore, chunk_count = build_vectorstore(uploaded_files)
                st.session_state.vectorstore = vectorstore
                st.session_state.chunk_count = chunk_count
            if st.session_state.vectorstore:
                st.success(f"Built knowledge base with {st.session_state.chunk_count} chunks.")

    if st.session_state.vectorstore is not None:
        st.info(f"Vector store ready with {st.session_state.chunk_count} chunks.")
    else:
        st.warning("No knowledge base built yet.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a question about your uploaded documents")

if question:
    if st.session_state.vectorstore is None:
        st.warning("Please upload documents and click Build / Rebuild first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.write(question)

    retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(question)

    print("Retrieved docs:", len(relevant_docs))
    for i, d in enumerate(relevant_docs[:4]):
        print(f"Doc {i+1}:", d.page_content[:200])

    history_text = format_history(st.session_state.messages[:-1])

    with st.chat_message("assistant"):
        response_stream = answer_question(question, relevant_docs, history_text)
        full_answer = st.write_stream(response_stream)

    st.session_state.messages.append({"role": "assistant", "content": full_answer})

    with st.expander("Sources used"):
        sources = get_sources(relevant_docs)
        if sources:
            for src in sources:
                st.write(f"- {src}")
        else:
            st.write("No sources found.")