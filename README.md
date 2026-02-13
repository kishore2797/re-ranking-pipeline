# 📊 Re-ranking Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.109+-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black" />
  <img src="https://img.shields.io/badge/ChromaDB-0.4+-FF6F00?style=flat-square" />
</p>

> **Two-stage retrieval** — Fast vector search returns N candidates; a cross-encoder re-ranks them to the top K for the LLM. Turns "close enough" into "exactly right."

Part of the [Mastering RAG](https://github.com/kishore2797/mastering-rag) ecosystem → tutorial: [rag-09-reranking-pipeline](https://github.com/kishore2797/rag-09-reranking-pipeline).

---

## 🌍 Real-World Scenario

> E-commerce search returns 50 products for "wireless noise-cancelling headphones for running." Vector search finds headphones, but position #1 might be a wired studio pair (semantically similar). After **cross-encoder re-ranking** — which reads the full query and each product description together — the right wireless sport headphones move to the top. Re-ranking turns "close enough" into "exactly right."

---

## 🏗️ What You'll Build

A full-stack RAG app that adds **cross-encoder re-ranking** (Cohere Rerank API or local BGE-reranker) after retrieval. Vector search returns N candidates; the re-ranker returns the top K for the LLM.

```
Query ──→ Vector Search (top N) ──→ Cross-Encoder Rerank ──→ Top K ──→ LLM
           Fast, approximate           Slow, precise            Best chunks
```

## 🔑 Key Concepts

- **Bi-encoder vs. cross-encoder** — Bi-encoders (embeddings) are fast; cross-encoders score query+doc together and are more accurate
- **Two-stage pipeline** — Use the fast model for recall, the precise model for ranking
- **Cohere Rerank** — Cloud API; easy to use, strong performance
- **BGE-reranker** — Local, free, no API dependency
- **N and K tuning** — Retrieve N, rerank to K; both affect quality and latency

## 🛠 Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.11+ · FastAPI · ChromaDB · Cohere Rerank · BGE-reranker · Sentence-Transformers |
| Frontend | React 19 · Vite · Tailwind CSS |

## 📁 Project Structure

```
re-ranking-pipeline/
├── backend/     # FastAPI: Chroma retrieval, pluggable re-ranker (Cohere / BGE), optional RAG answer
├── frontend/    # React + Vite: ingest documents, run query with rerank toggle and provider choice
└── README.md
```

## 🚀 Quick Start

### Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Set COHERE_API_KEY in .env for Cohere; BGE runs locally
uvicorn app.main:app --reload --port 8002
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5176** — proxy forwards `/api` to backend 8002.

## ✨ Features

- **First-stage retrieval** — Vector search (Chroma + sentence-transformers) returns N candidates
- **Re-ranking** — Optional step with Cohere Rerank API or local BGE-reranker; returns reordered top-k
- **Config** — Enable/disable rerank, choose provider (cohere | bge), set candidate count and top_n
- **Observability** — Response includes `retrieved_before_rerank` and `retrieved` (after rerank) plus optional RAG answer
