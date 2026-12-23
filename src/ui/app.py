"""
STEP 7b: Streamlit frontend for the GraphRAG system.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from src.agents.graph_rag_agent import ask
st.set_page_config(page_title="GraphRAG Enterprise Knowledge Engine", page_icon="🕸️", layout="wide")

st.title("🕸️ GraphRAG Enterprise Knowledge Engine")
st.caption("Multi-agent RAG combining knowledge graph traversal, community detection, and vector search.")

with st.sidebar:
    st.header("About this system")
    st.markdown("""
    **Pipeline:**
    1. 🧭 **Router** — classifies your question as local (specific fact) or global (broad theme)
    2. 🔍 **Retriever** — pulls context from vector search + knowledge graph, or community summaries
    3. 🧠 **Reasoner** — synthesizes an answer from the retrieved context
    4. ✅ **Verifier** — fact-checks the answer against the retrieved context

    **Stack:** NetworkX (graph) · Qdrant (vectors) · Groq/Llama (LLM) · LangGraph (orchestration)
    """)
    st.divider()
    st.markdown("**Example queries:**")
    st.markdown("- *What is retrieval-augmented generation?*")
    st.markdown("- *What are the main themes around AI ethics?*")
    st.markdown("- *Who founded OpenAI?*")

query = st.text_input("Ask a question about the knowledge base:", placeholder="e.g. What is a knowledge graph?")

if st.button("Ask", type="primary") or query:
    if query:
        with st.spinner("Running multi-agent pipeline..."):
            result = ask(query)

        search_type_label = "🌐 Global (theme-level)" if result["search_type"] == "global" else "🎯 Local (fact-level)"
        st.info(f"**Search type:** {search_type_label}")

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("✅ Verification")
        st.write(result["verification"])

        with st.expander("📄 Retrieved context (what the agents saw)"):
            st.text(result["context"])