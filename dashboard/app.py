import streamlit as st
import pandas as pd
import os
import sys

# Ensure pipelines module is accessible
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from pipelines import pipeline1_llm_only, pipeline2_basic_rag, pipeline3_graphrag
from evaluation.accuracy_eval import evaluate_bertscore, llm_judge

st.set_page_config(page_title="GraphRAG Benchmark", layout="wide")

st.title("GraphRAG Inference Benchmark — Quantum Papers")

st.markdown("""
This dashboard compares three approaches for answering questions over a corpus of 2M+ tokens of quantum computing papers:
1. **Pipeline 1: LLM-Only** (Gemini directly)
2. **Pipeline 2: Basic RAG** (ChromaDB + Sentence-Transformers)
3. **Pipeline 3: GraphRAG** (TigerGraph)
""")

# Load Index & Connections at Startup
@st.cache_resource
def load_resources():
    pipeline2_basic_rag.build_index()
    return True

with st.spinner("Loading vector index..."):
    load_resources()

question = st.text_input("Enter your question:", "What is quantum error correction?")

if st.button("Run All Pipelines"):
    with st.spinner("Running pipelines in parallel..."):
        # For simplicity in UI, we run sequentially here (streamlit threads can be tricky)
        p1_res = pipeline1_llm_only.run(question)
        p2_res = pipeline2_basic_rag.run(question)
        p3_res = pipeline3_graphrag.run(question)
        
        # Evaluate
        ref = "Provide a general explanation of quantum error correction." # Dummy ref if not in ground truth
        cands = [p1_res['answer'], p2_res['answer'], p3_res['answer']]
        bert_scores = evaluate_bertscore(cands, [ref, ref, ref])
        
        p1_judge = llm_judge(question, ref, p1_res['answer'])
        p2_judge = llm_judge(question, ref, p2_res['answer'])
        p3_judge = llm_judge(question, ref, p3_res['answer'])
        
        st.subheader("Results")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### Pipeline 1: LLM-Only")
            st.info(p1_res['answer'])
            st.metric("Tokens", p1_res['tokens'])
            st.metric("Latency", f"{p1_res['latency_ms']:.0f} ms")
            st.metric("Cost", f"${p1_res['cost_usd']:.6f}")
            st.metric("BERTScore", f"{bert_scores[0]:.4f}")
            st.metric("Judge", p1_judge)

        with col2:
            st.markdown("### Pipeline 2: Basic RAG")
            st.info(p2_res['answer'])
            st.metric("Tokens", p2_res['tokens'], delta=f"{p1_res['tokens'] - p2_res['tokens']} (vs P1)", delta_color="inverse")
            st.metric("Latency", f"{p2_res['latency_ms']:.0f} ms")
            st.metric("Cost", f"${p2_res['cost_usd']:.6f}")
            st.metric("BERTScore", f"{bert_scores[1]:.4f}")
            st.metric("Judge", p2_judge)

        with col3:
            st.markdown("### Pipeline 3: GraphRAG")
            st.info(p3_res['answer'])
            st.metric("Tokens", p3_res['tokens'], delta=f"{p2_res['tokens'] - p3_res['tokens']} (vs P2)", delta_color="inverse")
            st.metric("Latency", f"{p3_res['latency_ms']:.0f} ms")
            st.metric("Cost", f"${p3_res['cost_usd']:.6f}")
            st.metric("BERTScore", f"{bert_scores[2]:.4f}")
            st.metric("Judge", p3_judge)

        # Charts
        st.subheader("Comparisons")
        data = {
            "Pipeline": ["P1 (LLM-Only)", "P2 (Basic RAG)", "P3 (GraphRAG)"],
            "Tokens": [p1_res['tokens'], p2_res['tokens'], p3_res['tokens']],
            "Cost ($)": [p1_res['cost_usd'], p2_res['cost_usd'], p3_res['cost_usd']],
            "Latency (ms)": [p1_res['latency_ms'], p2_res['latency_ms'], p3_res['latency_ms']]
        }
        df = pd.DataFrame(data)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.bar_chart(df, x="Pipeline", y="Tokens", color="#FF4B4B")
        with c2:
            st.bar_chart(df, x="Pipeline", y="Cost ($)", color="#4B4BFF")
        with c3:
            st.bar_chart(df, x="Pipeline", y="Latency (ms)", color="#4BFF4B")
            
        if p2_res['tokens'] > 0:
            tok_red = (p2_res['tokens'] - p3_res['tokens']) / p2_res['tokens'] * 100
            st.success(f"**Token reduction vs Basic RAG:** {tok_red:.1f}%")
