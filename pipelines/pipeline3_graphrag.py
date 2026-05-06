import os
import time
import requests
import tiktoken
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

GRAPHRAG_API_URL = os.getenv("GRAPHRAG_API_URL", "http://localhost:8000/MyGraph/query")

MODEL_NAME = "gemini-flash-latest"
COST_INPUT_PER_1M = 0.10
COST_OUTPUT_PER_1M = 0.40

encoder = tiktoken.get_encoding("cl100k_base")

def run(query: str) -> dict:
    """
    Pipeline 3: GraphRAG.
    Queries the TigerGraph GraphRAG service.
    """
    start_time = time.perf_counter()
    
    try:
        response = requests.post(
            GRAPHRAG_API_URL,
            json={"query": query},
            timeout=120
        )
        response.raise_for_status()
        data = response.json()
        
        answer_text = data.get("natural_language_response", "")
        provided_tokens = data.get("tokens")
        
        if provided_tokens is not None:
            total_tokens = provided_tokens
            prompt_tokens = int(total_tokens * 0.8)
            completion_tokens = total_tokens - prompt_tokens
            cost_usd = (prompt_tokens / 1_000_000 * COST_INPUT_PER_1M) + (completion_tokens / 1_000_000 * COST_OUTPUT_PER_1M)
        else:
            context_used = data.get("context", "")
            prompt_text = f"Context: {context_used}\n\nQuestion: {query}"
            prompt_tokens = len(encoder.encode(prompt_text))
            completion_tokens = len(encoder.encode(answer_text))
            total_tokens = prompt_tokens + completion_tokens
            cost_usd = (prompt_tokens / 1_000_000 * COST_INPUT_PER_1M) + (completion_tokens / 1_000_000 * COST_OUTPUT_PER_1M)
            
    except Exception as e:
        # Service unavailable – return a graceful placeholder
        answer_text = f"GraphRAG service unavailable: {e}"
        total_tokens = 0
        cost_usd = 0.0

    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000

    return {
        "answer": answer_text,
        "tokens": total_tokens,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd
    }

if __name__ == "__main__":
    test_query = "What is quantum error correction?"
    print(f"Testing Pipeline 3 with query: '{test_query}'")
    result = run(test_query)
    print(result)
