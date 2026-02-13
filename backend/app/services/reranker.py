"""
Re-ranking pipeline: Cohere Rerank API or local BGE-reranker.
Takes (query, list of candidate docs) and returns reordered list with relevance scores.
"""
from __future__ import annotations

import logging
from typing import Any

import httpx

from app.settings import settings

logger = logging.getLogger(__name__)


def _cohere_rerank(query: str, documents: list[dict], top_n: int) -> list[dict]:
    """Use Cohere Rerank API (v2). documents are dicts with 'id', 'text', 'score', 'metadata'."""
    if not settings.cohere_api_key:
        logger.warning("Cohere API key not set; skipping rerank")
        return documents[:top_n]
    doc_texts = [d.get("text") or "" for d in documents]
    if not doc_texts:
        return []
    url = "https://api.cohere.com/v2/rerank"
    payload = {
        "model": settings.cohere_rerank_model,
        "query": query,
        "documents": doc_texts,
        "top_n": min(top_n, len(doc_texts)),
    }
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.cohere_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.exception("Cohere rerank failed: %s", e)
        return documents[:top_n]
    results = data.get("results") or []
    out = []
    for r in results:
        idx = r.get("index", 0)
        score = float(r.get("relevance_score", 0.0))
        if 0 <= idx < len(documents):
            doc = dict(documents[idx])
            doc["score"] = round(score, 4)
            out.append(doc)
    return out


def _bge_rerank(query: str, documents: list[dict], top_n: int) -> list[dict]:
    """Use local BGE-reranker (CrossEncoder)."""
    if not documents:
        return []
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        logger.warning("sentence_transformers not available; skipping BGE rerank")
        return documents[:top_n]
    model_name = settings.bge_rerank_model
    try:
        model = CrossEncoder(model_name, max_length=512)
    except Exception as e:
        logger.exception("BGE model load failed: %s", e)
        return documents[:top_n]
    pairs = [(query, d.get("text") or "") for d in documents]
    try:
        scores = model.predict(pairs)
    except Exception as e:
        logger.exception("BGE predict failed: %s", e)
        return documents[:top_n]
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    else:
        scores = list(scores)
    indexed = list(zip(range(len(documents)), scores))
    indexed.sort(key=lambda x: x[1], reverse=True)
    out = []
    for rank, (idx, score) in enumerate(indexed[:top_n]):
        doc = dict(documents[idx])
        doc["score"] = round(float(score), 4)
        doc["rank"] = rank + 1
        out.append(doc)
    return out


def rerank(
    query: str,
    documents: list[dict],
    top_n: int | None = None,
    provider: str | None = None,
) -> list[dict]:
    """
    Re-rank candidate documents. Each doc is dict with id, text, score, metadata.
    Returns reordered list of same structure with updated scores (and optional rank).
    """
    if not documents:
        return []
    top_n = top_n or settings.rerank_top_n
    provider = (provider or settings.rerank_provider).lower()
    if provider == "cohere":
        return _cohere_rerank(query, documents, top_n)
    if provider == "bge":
        return _bge_rerank(query, documents, top_n)
    logger.warning("Unknown rerank provider %s; returning original order", provider)
    return documents[:top_n]
