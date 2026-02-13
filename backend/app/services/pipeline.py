"""
Retrieval + optional re-ranking + optional RAG answer.
"""
from __future__ import annotations

from app.models.schemas import RetrievedChunk
from app.services import embeddings
from app.services.llm import llm_client
from app.services.reranker import rerank
from app.services.vector_store import query_vectors
from app.settings import settings

RAG_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
    "If the context does not contain enough information, say so. Do not make up facts. Be concise."
)


def retrieve_and_rerank(
    query: str,
    use_rerank: bool = True,
    rerank_provider: str | None = None,
    top_k: int = 5,
) -> tuple[list[dict], list[dict]]:
    """
    First-stage retrieval (vector search), then optionally re-rank.
    Returns (candidates_before_rerank, final_list) both as list of dicts with id, text, score, metadata.
    """
    vec = embeddings.embed_one(query)
    candidates_count = settings.retrieval_candidates if use_rerank else top_k
    candidates = query_vectors(vec, top_k=candidates_count)
    if not candidates:
        return [], []
    for i, c in enumerate(candidates):
        c["rank"] = i + 1
    if not use_rerank or not settings.rerank_enabled:
        return candidates, candidates[:top_k]
    provider = rerank_provider or settings.rerank_provider
    reranked = rerank(query, candidates, top_n=top_k, provider=provider)
    return candidates, reranked


def chunks_from_dicts(docs: list[dict]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=d.get("id", ""),
            text=d.get("text", ""),
            score=d.get("score", 0.0),
            metadata=d.get("metadata") or {},
            rank=d.get("rank"),
        )
        for d in docs
    ]


async def generate_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant context was retrieved."
    context_block = "\n\n".join(f"- {c.text}" for c in chunks)
    user = f"Context:\n{context_block}\n\nQuestion: {query}\n\nAnswer:"
    return await llm_client.generate(RAG_SYSTEM, user)
