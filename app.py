import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
# no langchain memory used; we use Streamlit session state for chat history
from typing import List


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_tensor=False).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], convert_to_tensor=False)[0].tolist()


load_dotenv()

st.set_page_config(page_title="AI/ML/DL RAG", layout="wide")

st.title("🤖 AI / ML / DL RAG Assistant")
st.markdown("Ask questions related to AI/ML/DL.")

# Local embeddings (use the same model as prepare_data)
embeddings = LocalEmbeddings(model_name="all-MiniLM-L6-v2")

# Load vector DB
vectorstore = FAISS.load_local(
    "vector_db",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# (no external memory) Streamlit session state holds chat history


def simple_qa(query: str):
    """Retrieve top docs and return concatenated text as a simple answer."""
    # Some Retriever implementations (VectorStoreRetriever) may not expose
    # `get_relevant_documents` in this environment — use the FAISS
    # vectorstore API directly which provides `similarity_search`.
    docs = vectorstore.similarity_search(query, k=3)
    # Build a simple answer from retrieved documents
    texts = [d.page_content for d in docs]
    answer = "\n\n---\n\n".join(texts) if texts else "No relevant documents found."
    return {"answer": answer, "source_documents": docs}

# Chat history state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if user_input := st.chat_input("Ask your question here..."):

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        response = simple_qa(user_input)
        answer = response["answer"]
        sources = response["source_documents"]

        st.markdown(answer)

        st.markdown("### 📄 Source Pages:")
        for doc in sources:
            page = doc.metadata.get("page", "Unknown")
            st.markdown(f"- Page {page}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )