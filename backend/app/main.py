from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import documents, query
from app.services.vector_store import seed_sample_documents


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        n = seed_sample_documents()
        print(f"Seeded {n} sample documents.")
    except Exception as e:
        print(f"Seed skipped: {e}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Re-ranking Pipeline API",
        version="0.1.0",
        description="Cross-encoder re-ranking (Cohere / BGE) for RAG",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    app.include_router(documents.router, prefix="/documents", tags=["documents"])
    app.include_router(query.router, prefix="/query", tags=["query"])

    return app


app = create_app()
