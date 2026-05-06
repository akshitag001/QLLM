import os
import json
import pandas as pd
from pipelines import pipeline1_llm_only, pipeline2_basic_rag, pipeline3_graphrag
from evaluation.accuracy_eval import evaluate_bertscore, llm_judge

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
QA_OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation", "ground_truth_qa.json")
RESULTS_CSV = os.path.join(os.path.dirname(__file__), "results.csv")

def run_full_benchmark():
    if not os.path.exists(QA_OUT):
        print(f"Ground truth Q&A not found at {QA_OUT}")
        return
        
    with open(QA_OUT, 'r', encoding='utf-8') as f:
        questions = json.load(f)
        
    results = []
    
    print(f"Running benchmark on {len(questions)} questions...")
    
    for i, q_obj in enumerate(questions):
        question = q_obj['question']
        ref = q_obj['reference_answer']
        print(f"\n[{i+1}/{len(questions)}] Question: {question}")
        
        # Pipeline 1
        print("  Running Pipeline 1 (LLM-Only)...")
        p1_res = pipeline1_llm_only.run(question)
        
        # Pipeline 2
        print("  Running Pipeline 2 (Basic RAG)...")
        p2_res = pipeline2_basic_rag.run(question)
        
        # Pipeline 3
        print("  Running Pipeline 3 (GraphRAG)...")
        p3_res = pipeline3_graphrag.run(question)
        
        # Accuracy Evaluation
        print("  Evaluating Answers...")
        # BERTScore
        cands = [p1_res['answer'], p2_res['answer'], p3_res['answer']]
        refs = [ref, ref, ref]
        bert_scores = evaluate_bertscore(cands, refs)
        
        # LLM Judge
        p1_judge = llm_judge(question, ref, p1_res['answer'])
        p2_judge = llm_judge(question, ref, p2_res['answer'])
        p3_judge = llm_judge(question, ref, p3_res['answer'])
        
        row = {
            "question": question,
            "reference_answer": ref,
            "p1_answer": p1_res['answer'],
            "p2_answer": p2_res['answer'],
            "p3_answer": p3_res['answer'],
            "p1_tokens": p1_res['tokens'],
            "p2_tokens": p2_res['tokens'],
            "p3_tokens": p3_res['tokens'],
            "p1_latency": p1_res['latency_ms'],
            "p2_latency": p2_res['latency_ms'],
            "p3_latency": p3_res['latency_ms'],
            "p1_cost": p1_res['cost_usd'],
            "p2_cost": p2_res['cost_usd'],
            "p3_cost": p3_res['cost_usd'],
            "p1_bertscore": bert_scores[0] if bert_scores else 0,
            "p2_bertscore": bert_scores[1] if bert_scores else 0,
            "p3_bertscore": bert_scores[2] if bert_scores else 0,
            "p1_judge": p1_judge,
            "p2_judge": p2_judge,
            "p3_judge": p3_judge
        }
        
        results.append(row)
        
    df = pd.DataFrame(results)
    
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nBenchmark complete. Results saved to {RESULTS_CSV}")
    
    # Compute Summary Stats
    if len(df) > 0:
        p2_tok_mean = df['p2_tokens'].mean()
        p3_tok_mean = df['p3_tokens'].mean()
        tok_red = ((p2_tok_mean - p3_tok_mean) / p2_tok_mean * 100) if p2_tok_mean > 0 else 0
        
        p2_cost_mean = df['p2_cost'].mean()
        p3_cost_mean = df['p3_cost'].mean()
        cost_red = ((p2_cost_mean - p3_cost_mean) / p2_cost_mean * 100) if p2_cost_mean > 0 else 0
        
        print("\n=== SUMMARY STATISTICS ===")
        print(f"Average Token Reduction (GraphRAG vs Basic RAG): {tok_red:.2f}%")
        print(f"Average Cost Reduction (GraphRAG vs Basic RAG): {cost_red:.2f}%")
        print("\nPass Rates (LLM-as-a-Judge):")
        print(f"  Pipeline 1 (LLM-Only): {(df['p1_judge'] == 'PASS').mean() * 100:.2f}%")
        print(f"  Pipeline 2 (Basic RAG): {(df['p2_judge'] == 'PASS').mean() * 100:.2f}%")
        print(f"  Pipeline 3 (GraphRAG): {(df['p3_judge'] == 'PASS').mean() * 100:.2f}%")
        print("\nAverage BERTScore F1:")
        print(f"  Pipeline 1 (LLM-Only): {df['p1_bertscore'].mean():.4f}")
        print(f"  Pipeline 2 (Basic RAG): {df['p2_bertscore'].mean():.4f}")
        print(f"  Pipeline 3 (GraphRAG): {df['p3_bertscore'].mean():.4f}")

if __name__ == "__main__":
    run_full_benchmark()
