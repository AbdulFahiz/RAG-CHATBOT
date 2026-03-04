# AI/ML/DL RAG Assistant

This repository contains a Streamlit-based Retrieval-Augmented Generation (RAG) application focused on AI, Machine Learning, and Deep Learning topics. The system uses locally-generated embeddings and a FAISS vector store to answer user queries from a prepared dataset.

## Features

- Local embeddings using SentenceTransformers (`all-MiniLM-L6-v2`).
- FAISS vectorstore for fast similarity search.
- Streamlit chat interface with session state for conversation history.
- Simple QA function that concatenates the most relevant pages.

## Setup

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd ai_rag_gemini
   ```

2. Create and activate a virtual environment (if not already done):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate  # Windows PowerShell
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Prepare vector store (run `prepare_data.py` if available). Ensure `vector_db` directory exists with indexed documents.

## Running the App

Execute the Streamlit application:
```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually http://localhost:8501) and start asking AI/ML/DL questions.

## Files

- `app.py` - Streamlit application source code.
- `prepare_data.py` - (Assumed) script for processing documents and creating the vector store.
- `vector_db/` - Directory containing FAISS index and associated metadata.

## Notes

- `allow_dangerous_deserialization=True` is used when loading FAISS index; only use with trusted data.
- Streamlit session state stores chat history between reruns.

## License

This project is provided as-is without any warranty. Adjust as needed for your use case.