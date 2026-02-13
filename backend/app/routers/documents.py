from fastapi import APIRouter

from app.models.schemas import IngestRequest, IngestResponse
from app.services.vector_store import add_documents

router = APIRouter()


@router.post("", response_model=IngestResponse, status_code=201)
def ingest(body: IngestRequest) -> IngestResponse:
    docs = [{"text": d.text, "metadata": d.metadata} for d in body.documents]
    count = add_documents(docs)
    return IngestResponse(count=count)
