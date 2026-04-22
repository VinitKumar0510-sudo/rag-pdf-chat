# PDF RAG Chat

Chat with any PDF using local AI — no API keys, runs fully on your machine.

## How It Works

```
PDF → chunks → sentence-transformer embeddings → FAISS index
User query → embed → nearest neighbor search → top-k chunks → Ollama LLM → answer
```

## Stack

| Component | Tool |
|-----------|------|
| Document parsing | PyMuPDF |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector search | FAISS |
| LLM | Ollama (llama3.2:1b) |
| UI | Streamlit |

## Setup

```bash
# Install Ollama and pull model
brew install ollama
ollama serve &
ollama pull llama3.2:1b

# Install dependencies
pip install streamlit sentence-transformers faiss-cpu pymupdf ollama

# Run
streamlit run app.py
```

## Features

- Upload any PDF and ask questions in natural language
- Answers grounded strictly in document content (no hallucination)
- Source chunks shown for every answer
- Swap PDFs without restarting

## Architecture Decisions

- **500-word chunks with 50-word overlap** — prevents context loss at boundaries
- **IndexFlatL2** — exact L2 search, sufficient for document-scale indexes
- **Context-constrained prompting** — LLM restricted to retrieved chunks only, reducing hallucination
