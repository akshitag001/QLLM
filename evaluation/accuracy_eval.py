import os
from bert_score import score
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

JUDGE_MODEL = "gemini-flash-latest"

def evaluate_bertscore(candidate_answers: list[str], reference_answers: list[str]) -> list[float]:
    if not candidate_answers or not reference_answers:
        return []
        
    P, R, F1 = score(
        candidate_answers, 
        reference_answers, 
        lang="en", 
        model_type="microsoft/deberta-xlarge-mnli",
        rescale_with_baseline=True
    )
    return F1.tolist()

def llm_judge(question: str, reference_answer: str, candidate_answer: str) -> str:
    prompt = f"""You are an expert judge. Given a question, a reference answer, and a candidate answer, respond with only PASS or FAIL.
PASS if the candidate answer is factually correct and addresses the question.
FAIL otherwise.

Question: {question}
Reference answer: {reference_answer}
Candidate answer: {candidate_answer}

Verdict:"""

    try:
        model = genai.GenerativeModel(JUDGE_MODEL)
        response = model.generate_content(prompt)
        verdict = response.text.strip().upper()
        if "PASS" in verdict:
            return "PASS"
        else:
            return "FAIL"
    except Exception as e:
        print(f"Error calling LLM Judge: {e}")
        return "ERROR"

if __name__ == "__main__":
    q = "What is quantum error correction?"
    ref = "Quantum error correction is a set of techniques used to protect quantum information from errors due to decoherence and other quantum noise."
    cand1 = "It's a way to fix errors in quantum computers caused by noise."
    cand2 = "It's a type of classical machine learning."
    
    print("Testing BERTScore:")
    f1_scores = evaluate_bertscore([cand1, cand2], [ref, ref])
    print(f"F1 Scores: {f1_scores}")
    
    print("\nTesting LLM Judge:")
    print(f"Candidate 1: {llm_judge(q, ref, cand1)}")
    print(f"Candidate 2: {llm_judge(q, ref, cand2)}")
