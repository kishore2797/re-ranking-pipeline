from __future__ import annotations

import uuid
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.services import embeddings
from app.settings import settings

COLLECTION_NAME = "knowledge"


def _get_client() -> chromadb.Client:
    if settings.chroma_persist_dir:
        return chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return chromadb.Client(ChromaSettings(anonymized_telemetry=False))


_client: chromadb.Client | None = None


def get_client() -> chromadb.Client:
    global _client
    if _client is None:
        _client = _get_client()
    return _client


def get_collection():
    client = get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(documents: list[dict]) -> int:
    if not documents:
        return 0
    texts = [d["text"] for d in documents]
    metas = [d.get("metadata", {}) for d in documents]
    for m, t in zip(metas, texts):
        m.setdefault("text", t)
    vecs = embeddings.embed_texts(texts)
    ids = [str(uuid.uuid4()) for _ in texts]
    coll = get_collection()
    coll.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metas)
    return len(ids)


def query_vectors(query_embedding: list[float], top_k: int = 20) -> list[dict[str, Any]]:
    coll = get_collection()
    n = coll.count()
    if n == 0:
        return []
    top_k = min(top_k, n)
    res = coll.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    out = []
    ids = res["ids"][0] if res["ids"] else []
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    dists = res["distances"][0] if res.get("distances") else []
    for i, (id_, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists or [0] * len(ids))):
        score = 1.0 / (1.0 + float(dist)) if dist is not None else 1.0
        out.append({
            "id": id_,
            "text": doc or (meta.get("text") if isinstance(meta, dict) else ""),
            "score": round(score, 4),
            "metadata": meta if isinstance(meta, dict) else {},
        })
    return out


def seed_sample_documents() -> int:
    sample = [
        {"text": "Invoices are due within 30 days. Late payments may incur a 1.5% monthly fee."},
        {"text": "ACME Corp payment terms: Net 15. For orders over $10,000 we offer Net 30."},
        {"text": "Request an extension at billing@company.com with your invoice number."},
        {"text": "Overdue invoices are in the Billing dashboard under 'Past Due'."},
        {"text": "We accept ACH, wire, and major credit cards. Wire details are in the invoice footer."},
        {"text": "Dispute resolution: submit within 14 days of invoice date. We respond within 5 business days."},
        {"text": "ACME Corp has three open invoices totaling $45,200. INV-8821 is 12 days overdue."},
        {"text": "Refund policy: full refund within 30 days if no services were rendered."},
    ]
    return add_documents([{"text": d["text"], "metadata": {}} for d in sample])
