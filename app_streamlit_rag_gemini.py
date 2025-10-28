import streamlit as st
import os
import pinecone
from utils.embed_utils import init_pinecone
from utils.query_utils import retrieve_relevant_docs
from utils.gemini_utils import init_gemini, generate_answer

# --- Setup ---
st.set_page_config(page_title="Medical RAG Chatbot", page_icon="💊")
st.title("💊 Medical RAG Chatbot (Gemini + Pinecone + LangChain)")

PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
INDEX_NAME = "medical-index"

# --- Initialize ---
index = init_pinecone(PINECONE_API_KEY, INDEX_NAME)
init_gemini(GEMINI_API_KEY)

# --- Chat UI ---
query = st.text_input("Ask your medical question:")
if st.button("Get Answer") and query:
    with st.spinner("Retrieving answer..."):
        docs = retrieve_relevant_docs(query, index)
        context = "\n\n".join(docs)
        answer = generate_answer(context, query)
        st.markdown(f"### 🧠 Answer:\n{answer}")
