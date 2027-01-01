"""Exercise the actual indexes in an isolated schema with deterministic unit vectors."""

import os
from unittest.mock import AsyncMock
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from app.cache.redis_cache import cache_key
from app.config import Settings
from app.db.repository import Repository
from app.retrieval.service import RetrievalService
from app.schemas import VerificationRequest
from app.verification.service import VerificationService
from scripts.ingest_scifact import Paper, ingest


class FixedEncoder:
    def encode_documents(self, ids, texts):
        return [[float(i == doc_id) for i in range(384)] for doc_id in ids], 0


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1", reason="Requires the Compose services"
)
async def test_upsert_indexes_and_redis():
    settings = Settings()
    schema = "test_" + uuid4().hex
    docs = [
        Paper(doc_id=1, title="Trials", abstract=["Asthma.", "Original sentence."]),
        Paper(doc_id=2, title="Study", abstract=["Pneumonia incidence."]),
    ]
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            conn.execute(
                sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema))
            )
            first = ingest(conn, docs, FixedEncoder(), settings, 1)
            assert ingest(conn, docs, FixedEncoder(), settings, 2) == first
            assert conn.execute("SELECT count(*) FROM documents").fetchone() == (2,)
            assert conn.execute(
                "SELECT truncated_count FROM corpus_state"
            ).fetchone() == (0,)
            async with AsyncConnectionPool(
                settings.database_url,
                kwargs={"options": f"-c search_path={schema},public"},
            ) as pool:
                repo = Repository(pool)
                doc = await repo.document(1)
                assert doc.sentences[1].text == "Original sentence."
                assert doc.sentences[1].sent_idx == 1
                assert sorted(
                    d for d, _ in await repo.fts("asthma AND pneumonia", 5)
                ) == [1, 2]
                assert await repo.fts("the and or", 5) == []
                assert await repo.fts("') | ! '", 5) == []
                for exact in [True, False]:
                    hits = await repo.dense([0, 1] + [0] * 382, 2, exact)
                    assert hits[0] == (1, 1.0)
                ranked = await repo.candidates([(2, 1), (1, 0.5)])
                assert [d.doc_id for d in ranked] == [2, 1]
                async with Redis.from_url(settings.redis_url) as cache:
                    assert await cache.ping()
                    request = VerificationRequest(claim=f"Asthma {schema}", mode="fts")
                    key = cache_key(request, "fts", settings, first)
                    client = AsyncMock()
                    client.predict.return_value = (
                        '{"doc_id":1,"label":"SUPPORT","evidence_sent_ids":[1],'
                        '"rationale":"Sentence 1 reports the outcome."}'
                    )
                    retriever = RetrievalService(settings, repo, None, None, None, None)
                    service = VerificationService(
                        settings, repo, retriever, cache, client
                    )
                    try:
                        cold = await service.verify(request)
                        assert cold.document_verdicts[0].evidences == [doc.sentences[1]]
                        assert 0 < await cache.ttl(key) <= settings.cache_ttl_sec
                        hot = await service.verify(request)
                        assert hot.metadata.cache_hit
                        assert hot.request_id != cold.request_id
                        client.predict.assert_awaited_once()
                        assert conn.execute(
                            "SELECT cache_hit FROM verification_logs ORDER BY created_at"
                        ).fetchall() == [(False,), (True,)]
                    finally:
                        await cache.delete(key)
        finally:
            conn.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )
