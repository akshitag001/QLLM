import os
import time
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# Configure API
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY is not set in the environment.")

genai.configure(api_key=api_key)

# We use gemini-flash-latest as the default for cost-efficiency
MODEL_NAME = "gemini-flash-latest"

# Cost per 1M tokens for Gemini 2.0 Flash
COST_INPUT_PER_1M = 0.10
COST_OUTPUT_PER_1M = 0.40

def run(query: str) -> dict:
    """
    Pipeline 1: LLM-Only.
    Sends the query directly to the LLM with no additional context.
    """
    model = genai.GenerativeModel(MODEL_NAME)
    
    start_time = time.perf_counter()
    
    # Generate response
    response = model.generate_content(query)
    
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000
    
    # Track tokens
    usage = response.usage_metadata
    prompt_tokens = usage.prompt_token_count if usage else 0
    completion_tokens = usage.candidates_token_count if usage else 0
    total_tokens = usage.total_token_count if usage else 0
    
    # Calculate cost
    cost_usd = (prompt_tokens / 1_000_000 * COST_INPUT_PER_1M) + (completion_tokens / 1_000_000 * COST_OUTPUT_PER_1M)
    
    answer_text = response.text if response.text else ""
    
    return {
        "answer": answer_text,
        "tokens": total_tokens,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd
    }

if __name__ == "__main__":
    # Test the pipeline
    test_query = "What is quantum error correction?"
    print(f"Testing Pipeline 1 with query: '{test_query}'")
    result = run(test_query)
    print(result)
