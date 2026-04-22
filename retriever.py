from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

def load_index(path="index"):
    index = faiss.read_index(f"{path}.faiss")
    with open(f"{path}.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def search(query, index, chunks, model_name="all-MiniLM-L6-v2", top_k=3):
    model = SentenceTransformer(model_name)
    query_vec = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    results = [chunks[i] for i in indices[0] if i < len(chunks)]
    return results

if __name__ == "__main__":
    index, chunks = load_index()
    query = input("Ask a question: ")
    results = search(query, index, chunks)
    print("\n--- Top Matching Chunks ---")
    for i, r in enumerate(results):
        print(f"\n[Chunk {i+1}]:\n{r}")
