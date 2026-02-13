# Re-ranking Pipeline — Backend

- **GET /health** — Liveness.
- **POST /documents** — Ingest documents. Body: `{ "documents": [{ "text": "...", "metadata": {} }] }`. Sample docs are seeded on startup.
- **POST /query** — Body: `query`, `use_rerank` (default true), `rerank_provider` (optional: `cohere` | `bge`), `top_k` (default 5), `generate_answer` (default true). Returns `retrieved_before_rerank`, `retrieved` (after rerank), and optional `answer`.

**Cohere**: Set `RERANK_PROVIDER=cohere` and `COHERE_API_KEY`. **BGE**: Set `RERANK_PROVIDER=bge` (default); uses local `sentence-transformers` CrossEncoder with `BAAI/bge-reranker-base` (no API key).
