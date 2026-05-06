import os
import json
import time
import tiktoken
import chromadb
from chromadb.config import Settings
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# Configure API
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY is not set in the environment.")

genai.configure(api_key=api_key)

MODEL_NAME = "gemini-flash-latest"
COST_INPUT_PER_1M = 0.10
COST_OUTPUT_PER_1M = 0.40

# Initialize Tokenizer and Embedding Model
encoder = tiktoken.get_encoding("cl100k_base")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Setup ChromaDB
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CHROMA_DB_PATH = os.path.join(DATA_DIR, "chroma_db")
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

COLLECTION_NAME = "quantum_papers"

def chunk_text(text: str, max_tokens: int = 512, overlap: int = 50) -> list[str]:
    """Splits text into chunks of max_tokens with the specified overlap."""
    tokens = encoder.encode(text)
    chunks = []
    
    if len(tokens) == 0:
        return chunks

    i = 0
    while i < len(tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk_text = encoder.decode(chunk_tokens)
        chunks.append(chunk_text)
        i += max_tokens - overlap
        
    return chunks

def build_index():
    """Builds the ChromaDB index from all_papers.jsonl."""
    print("Building Basic RAG Index...")
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    
    all_papers_path = os.path.join(DATA_DIR, "all_papers.jsonl")
    if not os.path.exists(all_papers_path):
        print(f"Dataset not found at {all_papers_path}. Run fetch_dataset.py first.")
        return

    # Check if already populated to avoid re-indexing
    if collection.count() > 0:
        print(f"Collection already has {collection.count()} items. Skipping index build.")
        return

    documents = []
    metadatas = []
    ids = []

    with open(all_papers_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            paper = json.loads(line)
            
            arxiv_id = paper['id']
            title = paper['title']
            full_text = paper.get('full_text', '')
            
            chunks = chunk_text(full_text, max_tokens=512, overlap=50)
            
            for idx, chunk in enumerate(chunks):
                doc_id = f"{arxiv_id}_{idx}"
                
                documents.append(chunk)
                metadatas.append({
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "chunk_index": idx
                })
                ids.append(doc_id)
                
                if len(documents) >= 1000:
                    embeddings = embedding_model.encode(documents).tolist()
                    collection.add(
                        documents=documents,
                        embeddings=embeddings,
                        metadatas=metadatas,
                        ids=ids
                    )
                    documents, metadatas, ids = [], [], []

    if documents:
        embeddings = embedding_model.encode(documents).tolist()
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
    
    print(f"Index built successfully with {collection.count()} chunks.")

def run(query: str, top_k: int = 5) -> dict:
    """
    Pipeline 2: Basic RAG.
    Retrieves relevant chunks and sends them along with the query to the LLM.
    """
    start_time = time.perf_counter()
    
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    query_embedding = embedding_model.encode(query).tolist()
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    retrieved_chunks = results['documents'][0]
    retrieved_metadatas = results['metadatas'][0]
    
    sources = [{"arxiv_id": m["arxiv_id"], "title": m["title"]} for m in retrieved_metadatas]
    
    context = "\n\n---\n\n".join(retrieved_chunks)
    
    prompt = f"""You are a helpful assistant answering questions based on the provided research papers.
Answer the following question using ONLY the context provided below. If you cannot answer it based on the context, say "I cannot answer this based on the provided context."

Context:
{context}

Question: {query}
Answer:"""

    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000
    
    usage = response.usage_metadata
    prompt_tokens = usage.prompt_token_count if usage else 0
    completion_tokens = usage.candidates_token_count if usage else 0
    total_tokens = usage.total_token_count if usage else 0
    
    cost_usd = (prompt_tokens / 1_000_000 * COST_INPUT_PER_1M) + (completion_tokens / 1_000_000 * COST_OUTPUT_PER_1M)
    
    answer_text = response.text if response.text else ""
    
    return {
        "answer": answer_text,
        "tokens": total_tokens,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
        "sources": sources
    }

if __name__ == "__main__":
    build_index()
    test_query = "What is quantum error correction?"
    print(f"Testing Pipeline 2 with query: '{test_query}'")
    result = run(test_query)
    print(result)
