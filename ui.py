import streamlit as st
from src.search import RAGSearch

st.set_page_config(page_title="Cyber Security RAG Assistant", layout="wide")
st.title("🔐 Cyber Security RAG - Q/A Assistant")

# Load RAG system once
@st.cache_resource
def load_rag():
    return RAGSearch()

rag = load_rag()

# Input box
query = st.text_input("🔍 Ask a question related to Cyber Security:")

# Number of retrieved chunks
top_k = st.slider("Top-K Results", 1, 10, 5)

# Submit button
if st.button("Get Answer"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching knowledge base..."):
            answer = rag.search_and_answer(query, top_k=top_k)
        st.success("Answer:")
        st.write(answer)
