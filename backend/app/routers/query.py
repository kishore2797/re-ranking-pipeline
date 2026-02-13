from fastapi import APIRouter

from app.models.schemas import QueryRequest, QueryResponse
from app.services.pipeline import chunks_from_dicts, generate_answer, retrieve_and_rerank

router = APIRouter()


@router.post("", response_model=QueryResponse)
async def query(body: QueryRequest) -> QueryResponse:
    before, after = retrieve_and_rerank(
        query=body.query,
        use_rerank=body.use_rerank,
        rerank_provider=body.rerank_provider,
        top_k=body.top_k,
    )
    before_chunks = chunks_from_dicts(before)
    after_chunks = chunks_from_dicts(after)
    answer = None
    if body.generate_answer:
        answer = await generate_answer(body.query, after_chunks)
    return QueryResponse(
        query=body.query,
        use_rerank=body.use_rerank,
        rerank_provider=body.rerank_provider,
        retrieved_before_rerank=before_chunks,
        retrieved=after_chunks,
        answer=answer,
    )
