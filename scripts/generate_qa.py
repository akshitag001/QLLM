import os
import json
import random
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

MODEL_NAME = "gemini-2.0-flash"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
ALL_PAPERS = os.path.join(DATA_DIR, "all_papers.jsonl")
QA_OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation", "ground_truth_qa.json")

def generate_qa_pairs():
    papers = []
    with open(ALL_PAPERS, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                papers.append(json.loads(line))
                
    random.seed(42)
    sample_papers = random.sample(papers, min(len(papers), 20))
    
    model = genai.GenerativeModel(MODEL_NAME)
    qa_pairs = []
    
    print("Generating 50 Q&A pairs. This might take a minute...")
    
    for paper in sample_papers:
        if len(qa_pairs) >= 50:
            break
            
        text_sample = paper.get('abstract', '') + "\n" + paper.get('full_text', '')[:2000]
        
        prompt = f"""Based on the following academic text about quantum computing, generate 3 factual question and answer pairs.
The questions must be answerable solely based on the text. The answers should be concise but complete.
Return the result EXACTLY as a JSON array of objects with "question" and "reference_answer" keys. No markdown blocks, just raw JSON.

Text: {text_sample}
"""
        try:
            response = model.generate_content(prompt)
            resp_text = response.text.strip()
            if resp_text.startswith("```json"):
                resp_text = resp_text[7:-3].strip()
            elif resp_text.startswith("```"):
                resp_text = resp_text[3:-3].strip()
                
            pairs = json.loads(resp_text)
            for pair in pairs:
                if 'question' in pair and 'reference_answer' in pair:
                    qa_pairs.append(pair)
                    
            print(f"Generated {len(qa_pairs)}/50 pairs so far...")
        except Exception as e:
            print(f"Failed to generate for a paper: {e}")
            continue
            
    final_pairs = qa_pairs[:50]
    os.makedirs(os.path.dirname(QA_OUT), exist_ok=True)
    with open(QA_OUT, 'w', encoding='utf-8') as f:
        json.dump(final_pairs, f, indent=2, ensure_ascii=False)
        
    print(f"Saved {len(final_pairs)} Q&A pairs to {QA_OUT}")

if __name__ == "__main__":
    generate_qa_pairs()
