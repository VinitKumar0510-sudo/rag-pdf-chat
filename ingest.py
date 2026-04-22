import fitz  # pymupdf
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

def load_pdf(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def build_index(chunks, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings

def save_index(index, chunks, path="index"):
    faiss.write_index(index, f"{path}.faiss")
    with open(f"{path}.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print(f"Saved {len(chunks)} chunks to index.")

if __name__ == "__main__":
    import sys
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"
    print(f"Loading {pdf_path}...")
    text = load_pdf(pdf_path)
    print(f"Chunking text ({len(text)} chars)...")
    chunks = chunk_text(text)
    print(f"Building embeddings for {len(chunks)} chunks...")
    index, _ = build_index(chunks)
    save_index(index, chunks)
    print("Done! Index ready.")
