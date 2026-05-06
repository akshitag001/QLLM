# QLLM: GraphRAG vs. Basic RAG Benchmark

![GraphRAG Dashboard](https://img.shields.io/badge/Project-GraphRAG-blue.svg)
![Python](https://img.shields.io/badge/Python-3.9+-green.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)

## 🚀 Overview

**QLLM** (Quantum LLM Benchmarking) is a comprehensive framework designed to evaluate and compare three distinct approaches for answering complex questions over a large corpus of scientific literature (specifically 2M+ tokens of Quantum Computing papers).

The project benchmarks:
1.  **Pipeline 1: LLM-Only** – Direct inference using Google's Gemini Flash.
2.  **Pipeline 2: Basic RAG** – Vector-based retrieval using ChromaDB and Sentence-Transformers.
3.  **Pipeline 3: GraphRAG** – Knowledge Graph-based retrieval using **TigerGraph**, optimized for complex relationship mapping.

## 📊 Key Metrics Tracked
- **Token Efficiency**: Measures context window usage and reduction.
- **Latency**: End-to-end response time (ms).
- **Cost**: Inference cost estimation based on token counts.
- **Accuracy**: Automated evaluation using **BERTScore** and **LLM-as-a-Judge**.

---

## 🛠️ Project Structure

```text
├── benchmark/         # Scripts for automated batch benchmarking
├── dashboard/         # Streamlit UI for real-time comparison
│   └── app.py         # Main dashboard entry point
├── evaluation/        # Evaluation logic (BERTScore, LLM Judge)
├── graph-rag/         # Configuration and infrastructure for TigerGraph
├── pipelines/         # Implementation of the 3 benchmarking pipelines
├── scripts/           # Data collection (Arxiv) and preprocessing scripts
├── requirements.txt   # Project dependencies
└── .env.example       # Template for environment variables
```

---

## 🚦 Getting Started

### 1. Prerequisites
- Python 3.9+
- A Google Gemini API Key
- A TigerGraph instance (local or cloud)

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/akshitag001/QLLM.git
cd QLLM
pip install -r requirements.txt
```

### 3. Environment Setup
Create a `.env` file based on `.env.example`:
```bash
cp .env.example .env
```
Fill in your credentials:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
TIGERGRAPH_HOST=your_tigergraph_host
TIGERGRAPH_USERNAME=tigergraph
TIGERGRAPH_PASSWORD=tigergraph
TIGERGRAPH_GRAPH=MyGraph
```

### 4. Data Preparation
Fetch and process papers from Arxiv:
```bash
python scripts/fetch_dataset.py
python scripts/prepare_graphrag_data.py
```

### 5. Running the Dashboard
Launch the comparison dashboard:
```bash
streamlit run dashboard/app.py
```

---

## 🔍 How it Works

### Pipeline 3: GraphRAG
Unlike standard RAG which relies on semantic similarity of text chunks, GraphRAG leverages **TigerGraph** to navigate the relationships between concepts, authors, and experimental results. This allows for:
- Higher precision in multi-hop reasoning.
- Significant reduction in noise within the prompt context.
- Better handling of structured scientific data.

---

## 📜 License
This project is for benchmarking and research purposes.

---

**Developed with ❤️ for the Quantum AI Community.**
