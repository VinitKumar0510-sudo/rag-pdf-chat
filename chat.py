import ollama
from retriever import load_index, search

def ask(query, index, chunks):
    relevant_chunks = search(query, index, chunks)
    context = "\n\n".join(relevant_chunks)
    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {query}

Answer:"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"], relevant_chunks

if __name__ == "__main__":
    index, chunks = load_index()
    while True:
        query = input("\nYou: ")
        if query.lower() in ["exit", "quit"]:
            break
        answer, sources = ask(query, index, chunks)
        print(f"\nAI: {answer}")
        print(f"\n[Sources used: {len(sources)} chunks]")
