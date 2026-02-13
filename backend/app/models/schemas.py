from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentInput]


class IngestResponse(BaseModel):
    count: int


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    rank: int | None = None


class QueryRequest(BaseModel):
    query: str
    use_rerank: bool = True
    rerank_provider: str | None = None  # cohere | bge; None = use settings default
    top_k: int = 5
    generate_answer: bool = True


class QueryResponse(BaseModel):
    query: str
    use_rerank: bool
    rerank_provider: str | None
    retrieved_before_rerank: list[RetrievedChunk] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    answer: str | None = None
