import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
from typing import List

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_tensor=False).tolist()
    
    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], convert_to_tensor=False)[0].tolist()

load_dotenv()

# Load multiple PDFs
pdf_files = [f for f in os.listdir(".") if f.endswith(".pdf")]

if not pdf_files:
    print("❌ No PDF files found in the directory!")
    exit(1)

print(f"📄 Found {len(pdf_files)} PDF files: {pdf_files}")

documents = []

for pdf in pdf_files:
    try:
        loader = PyPDFLoader(pdf)
        documents.extend(loader.load())
        print(f"✅ Loaded: {pdf}")
    except Exception as e:
        print(f"⚠️ Error loading {pdf}: {e}")

# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

docs = text_splitter.split_documents(documents)

# Local embeddings (FREE - no API key needed)
embeddings = LocalEmbeddings(model_name="all-MiniLM-L6-v2")

# Create FAISS vector store
vectorstore = FAISS.from_documents(docs, embeddings)

vectorstore.save_local("vector_db")

print("✅ Vector database created successfully!")