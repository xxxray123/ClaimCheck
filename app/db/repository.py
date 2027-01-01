import json

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.schemas import Candidate, Document, Sentence

# Let PostgreSQL use the same English stopwords and stemming as documents.tsv.
FTS = """
    WITH terms AS (
        SELECT to_tsvector('english', %s) AS tokens
    ), q AS (
        SELECT to_tsquery('simple', string_agg(quote_literal(term), ' | ')) AS query
        FROM terms, unnest(tsvector_to_array(tokens)) AS term
    )
    SELECT doc_id, ts_rank_cd(tsv, query) AS score FROM documents, q
    WHERE tsv @@ query ORDER BY score DESC, doc_id LIMIT %s
"""
DENSE = """
    SELECT doc_id, 1 - (embedding <=> %s::vector) AS score
    FROM documents ORDER BY embedding <=> %s::vector LIMIT %s
"""


class Repository:
    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool

    async def document(self, doc_id: int):
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT title, sentences FROM documents WHERE doc_id=%s", (doc_id,)
                )
            ).fetchone()
        if row:
            return Document(
                doc_id=doc_id,
                title=row[0],
                sentences=[
                    Sentence(sent_idx=i, text=text) for i, text in enumerate(row[1])
                ],
            )

    async def abstracts(self):
        async with self.pool.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT doc_id, abstract FROM documents ORDER BY doc_id"
                )
            ).fetchall()

    async def candidates(self, ranked):
        if not ranked:
            return []
        async with (
            self.pool.connection() as conn,
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute(
                "SELECT doc_id,title,abstract FROM documents WHERE doc_id = ANY(%s)",
                ([doc_id for doc_id, _ in ranked],),
            )
            rows = {row["doc_id"]: row async for row in cur}
        return [Candidate(**rows[doc_id], score=score) for doc_id, score in ranked]

    async def fts(self, claim, n):
        async with self.pool.connection() as conn:
            return await (await conn.execute(FTS, (claim, n))).fetchall()

    async def dense(self, vector, n, exact):
        value = json.dumps(vector, allow_nan=False)
        async with self.pool.connection() as conn, conn.transaction():
            if exact:
                await conn.execute("SET LOCAL enable_indexscan = off")
            else:
                await conn.execute("SET LOCAL hnsw.ef_search = 80")
            return await (await conn.execute(DENSE, (value, value, n))).fetchall()

    async def corpus_version(self):
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute("SELECT corpus_version FROM corpus_state")
            ).fetchone()
        if row is None:
            raise RuntimeError("Corpus version unavailable")
        return row[0]

    async def log_verification(self, result):
        from psycopg.types.json import Jsonb

        meta = result.metadata
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO verification_logs
                  (id, claim, retrieval_mode, top_k, status, claim_verdict,
                   conflict_detected, document_verdicts, guardrail_status,
                   cache_hit, token_usage, latency_ms)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
                (
                    result.request_id,
                    result.claim,
                    meta.retrieval_mode,
                    meta.top_k,
                    result.status,
                    result.claim_verdict,
                    result.conflict_summary.conflict_detected,
                    Jsonb([doc.model_dump() for doc in result.document_verdicts]),
                    meta.guardrail_status,
                    meta.cache_hit,
                    Jsonb(meta.token_usage.model_dump()),
                    Jsonb(meta.latency_ms.model_dump()),
                ),
            )
