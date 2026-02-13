# Project 9: Re-ranking Pipeline

Full-stack app that adds **cross-encoder re-ranking** (Cohere Rerank or BGE-reranker) after retrieval to improve top-k relevance for RAG.

## Structure

- **backend/** — FastAPI: Chroma retrieval, pluggable re-ranker (Cohere / BGE), optional RAG answer
- **frontend/** — React + Vite: ingest documents, run query with rerank toggle and provider choice, see before/after order and answer

## Quick start

**Backend**

```bash
cd re-ranking-pipeline/backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Set COHERE_API_KEY in .env for Cohere; BGE runs locally
uvicorn app.main:app --reload --port 8002
```

**Frontend**

```bash
cd re-ranking-pipeline/frontend
npm install
npm run dev
```

Open http://localhost:5176 — proxy forwards `/api` to backend (8002).

## Features

- **First-stage retrieval**: Vector search (Chroma + sentence-transformers) returns N candidates.
- **Re-ranking**: Optional step with Cohere Rerank API or local BGE-reranker; returns reordered top-k.
- **Config**: Enable/disable rerank, choose provider (cohere | bge), set candidate count and top_n.
- **Observability**: Response includes `retrieved_before_rerank` and `retrieved` (after rerank) plus optional RAG answer.
