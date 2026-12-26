import streamlit as st
from langchain.messages import AIMessage, HumanMessage

from rag_core import create_rag_chain, create_vector_store, get_llm, retrieve_context


st.set_page_config(page_title="CampusAI · LangChain Demo", page_icon="🎓", layout="centered")
st.title("🎓 CampusAI — Course Assistant")
st.caption("LangChain + Groq (cloud LLM) + local embeddings + RAG | Fictional course policies")

with st.sidebar:
    st.subheader("📚 Classroom project")
    st.markdown("**LLM:** `openai/gpt-oss-120b` on Groq Free Tier")
    st.markdown("**Embeddings:** `all-MiniLM-L6-v2` on CPU")
    st.markdown("**Retrieval:** in-memory cosine similarity")
    st.info("All sample documents are fictional, not official university policies.")
    if st.button("🧹 Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

@st.cache_resource(show_spinner="📖 Preparing documents and local embeddings (first run downloads a small model)...")
def load_knowledge_base():
    return create_vector_store()

try:
    store, chunks = load_knowledge_base()
    chain = create_rag_chain()
except Exception as exc:
    st.error(f"Setup problem: {exc}")
    st.info("Install requirements, set GROQ_API_KEY in .env, and allow the first embedding-model download.")
    st.stop()


with st.sidebar:
    st.success(f"Knowledge base ready: {len(chunks)} text chunks")
    st.markdown("**Questions to try**")
    st.markdown("- When is the first absence warning?\n- What is the final exam weight?\n- What is the Week 5 assignment?\n- Who teaches the course?\n- What is the campus bus timetable?")


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about CS201 policies, grades, deadlines...")
if question:
    # Capture history BEFORE adding the current user turn.
    old_messages = st.session_state.messages[-6:]
    history = [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in old_messages
    ]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("🔎 Retrieving documents and asking Groq..."):
                context, source_docs = retrieve_context(store, question, k=3)
                answer = chain.invoke({
                    "question": question,
                    "context": context,
                    "history": history,
                })
            st.markdown(answer)
            with st.expander("🔍 Retrieved evidence — inspect the RAG step"):
                for index, doc in enumerate(source_docs, start=1):
                    st.markdown(f"**{index}. {doc.metadata.get('source', 'Unknown')}**")
                    st.write(doc.page_content)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.caption("If you see 429, the free-tier request/token limit was exceeded. Retry later.")
