from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    api_host: str = "0.0.0.0"
    api_port: int = 8002

    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    chroma_persist_dir: str | None = None

    # Re-ranking
    rerank_enabled: bool = True
    rerank_provider: str = "bge"  # cohere | bge
    cohere_api_key: str | None = None
    cohere_rerank_model: str = "rerank-v3.5"
    bge_rerank_model: str = "BAAI/bge-reranker-base"
    retrieval_candidates: int = 20  # how many to fetch before rerank
    rerank_top_n: int = 5  # how many to return after rerank
    default_top_k: int = 5  # default for API when not specified


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
