import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st
from rag.retriever import Retriever
from rag.generator import generate

st.set_page_config(page_title="ArXiv RAG", page_icon="📄", layout="wide")
st.title("📄 Scientific Paper Q&A")
st.caption("Ask questions about ML/AI research. Answers are grounded in ArXiv abstracts retrieved via BM25.")

# Load retriever once
@st.cache_resource
def load_retriever():
    return Retriever()

retriever = load_retriever()

# Sidebar
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Papers to retrieve (top-k)", min_value=3, max_value=10, value=5)

    st.header("Example Questions")
    examples = [
        "What methods are used for image segmentation?",
        "How do transformers work in NLP?",
        "What are the latest advances in reinforcement learning?",
        "How is graph neural networks used in practice?",
        "What are common techniques for training large language models?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

# Session state
if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# Render history
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("papers"):
            with st.expander(f"Retrieved papers ({len(msg['papers'])})"):
                for i, p in enumerate(msg["papers"], 1):
                    st.markdown(f"**[{i}] [{p['title']}]({p['url']})**")
                    st.caption(f"Authors: {', '.join(p['authors'])} | BM25 score: {p['score']}")
                    st.markdown(p['abstract'][:300] + "...")
                    st.divider()

# Handle input
question = st.chat_input("Ask a research question...") or st.session_state.pop("pending", None)

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving papers..."):
            papers = retriever.retrieve(question, top_k=top_k)

        with st.spinner("Generating answer..."):
            answer = generate(question, papers)

        st.markdown(answer)

        if papers:
            with st.expander(f"Retrieved papers ({len(papers)})"):
                for i, p in enumerate(papers, 1):
                    st.markdown(f"**[{i}] [{p['title']}]({p['url']})**")
                    st.caption(f"Authors: {', '.join(p['authors'])} | BM25 score: {p['score']}")
                    st.markdown(p['abstract'][:300] + "...")
                    st.divider()

    st.session_state.history.append({
        "role": "assistant",
        "content": answer,
        "papers": papers,
    })
