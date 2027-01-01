from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Mode = Literal["fts", "bm25", "dense", "hybrid", "hybrid_rerank"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://claimcheck:claimcheck@localhost:5432/claimcheck"
    redis_url: str = "redis://localhost:6379/0"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    embedding_max_tokens: int = Field(512, ge=8, le=512)
    reranker_max_tokens: int = Field(512, ge=8, le=512)
    rrf_k: int = Field(60, gt=0)
    default_retrieval_mode: Mode = "dense"
    hybrid_lexical: Literal["fts", "bm25"] = "fts"
    dense_use_exact_scan: bool = False
    llm_provider: Literal["openai", "openai_compatible", "gemini", "mock"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    llm_timeout_sec: float = Field(15, gt=0)
    llm_max_concurrency: int = Field(8, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=5)
    max_guardrail_retries: int = Field(1, ge=0, le=1)
    cache_ttl_sec: int = Field(86400, gt=0)
    corpus_version: str = "scifact-v1"
    prompt_version: str = "v1"
    model_executor_workers: int = Field(2, gt=0)
    data_dir: Path = Path("data/scifact")
    log_level: str = "INFO"

    llm_input_usd_per_million: float | None = Field(None, ge=0)
    llm_output_usd_per_million: float | None = Field(None, ge=0)
