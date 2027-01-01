import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path as FilePath
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg import Error as DatabaseError
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import Settings
from app.db.repository import Repository
from app.retrieval.bm25 import BM25
from app.retrieval.embedder import Embedder
from app.retrieval.reranker import ClaimTooLong, Reranker
from app.retrieval.service import RetrievalService
from app.schemas import (
    Document,
    RetrievalRequest,
    RetrievalResult,
    VerificationRequest,
    VerificationResult,
)
from app.verification.llm_client import LLMClient
from app.verification.service import VerificationService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    logging.basicConfig(level=settings.log_level)
    pool = AsyncConnectionPool(
        settings.database_url,
        open=False,
        min_size=1,
        timeout=3,
        kwargs={"connect_timeout": 3},
    )
    redis = Redis.from_url(
        settings.redis_url, socket_connect_timeout=2, socket_timeout=2
    )
    app.state.repo = Repository(pool)
    app.state.redis = redis
    app.state.retriever = None
    app.state.verifier = None
    http = httpx.AsyncClient()
    await pool.open()
    try:
        with ThreadPoolExecutor(
            max_workers=settings.model_executor_workers
        ) as executor:
            try:
                rows = await app.state.repo.abstracts()
                if rows:
                    loop = asyncio.get_running_loop()
                    bm25 = await loop.run_in_executor(executor, BM25, rows)
                    embedder = await loop.run_in_executor(executor, Embedder, settings)
                    reranker = await loop.run_in_executor(executor, Reranker, settings)
                    app.state.retriever = RetrievalService(
                        settings, app.state.repo, bm25, embedder, reranker, executor
                    )
                    app.state.verifier = VerificationService(
                        settings,
                        app.state.repo,
                        app.state.retriever,
                        redis,
                        LLMClient(settings, http),
                    )
                else:
                    logger.warning("Corpus empty. Ingest SciFact and restart API.")
            except Exception:
                logger.exception(
                    "Retrieval startup failed. Check /v1/health and restart after recovery."
                )
            yield
    finally:
        await http.aclose()
        await redis.aclose()
        await pool.close()


app = FastAPI(title="ClaimCheck", lifespan=lifespan)
web_dir = FilePath(__file__).with_name("web")
app.mount("/assets", StaticFiles(directory=web_dir), name="assets")


@app.get("/", include_in_schema=False)
async def workspace():
    return FileResponse(web_dir / "index.html")


@app.post("/v1/verify", response_model=VerificationResult)
async def verify(body: VerificationRequest, request: Request):
    verifier = request.app.state.verifier
    if verifier is None:
        raise HTTPException(503, "Retrieval models or corpus unavailable")
    try:
        result = await verifier.verify(body)
    except ClaimTooLong as exc:
        raise HTTPException(422, str(exc)) from exc
    if result.status == "error":
        return JSONResponse(result.model_dump(mode="json"), status_code=503)
    return result


@app.exception_handler(PoolTimeout)
@app.exception_handler(DatabaseError)
async def db_failure(request, exc):
    return JSONResponse({"detail": "Database unavailable"}, status_code=503)


@app.get("/v1/health")
async def health(request: Request):
    state = request.app.state
    postgres = pgvector = redis = False
    count = 0
    try:
        async with state.repo.pool.connection() as conn:
            postgres = True
            pgvector, count = await (
                await conn.execute("""
                SELECT EXISTS (SELECT FROM pg_extension WHERE extname='vector'),
                       (SELECT count(*) FROM documents)
            """)
            ).fetchone()
    except (DatabaseError, PoolTimeout):
        logger.warning("Database health check failed", exc_info=True)
    try:
        redis = await state.redis.ping()
    except RedisError:
        logger.warning("Redis health check failed", exc_info=True)
    models = state.retriever is not None
    ready = all([postgres, pgvector, redis, models, count])
    return JSONResponse(
        {
            "status": "ok" if ready else "unavailable",
            "postgres": postgres,
            "pgvector": pgvector,
            "redis": redis,
            "models_loaded": models,
            "corpus_count": count,
        },
        status_code=200 if ready else 503,
    )


@app.get("/v1/documents/{doc_id}", response_model=Document)
async def document(doc_id: Annotated[int, Path(gt=0, le=2**63 - 1)], request: Request):
    doc = await request.app.state.repo.document(doc_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return doc


@app.post("/v1/retrieve", response_model=RetrievalResult)
async def retrieve(body: RetrievalRequest, request: Request):
    service = request.app.state.retriever
    if service is None:
        raise HTTPException(503, "Retrieval models or corpus unavailable")
    try:
        return await service.retrieve(body)
    except ClaimTooLong as exc:
        raise HTTPException(422, str(exc)) from exc
