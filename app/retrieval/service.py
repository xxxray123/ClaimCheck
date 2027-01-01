import asyncio
from time import perf_counter

from app.retrieval.fusion import rrf
from app.schemas import RetrievalRequest, RetrievalResult


class RetrievalService:
    def __init__(self, settings, repository, bm25, embedder, reranker, executor):
        self.settings = settings
        self.repo = repository
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker
        self.executor = executor

    async def run_model(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, fn, *args
        )

    async def dense(self, claim, n):
        (vector,) = await self.run_model(self.embedder.encode, [claim])
        return await self.repo.dense(vector, n, self.settings.dense_use_exact_scan)

    async def lexical(self, mode, claim, n):
        if mode == "fts":
            return await self.repo.fts(claim, n)
        return await self.run_model(self.bm25.search, claim, n)

    async def retrieve(self, request: RetrievalRequest):
        start = perf_counter()
        claim, k = request.claim, request.top_k
        mode = request.mode or self.settings.default_retrieval_mode
        pool_size = max(20, k * 4)
        depth = max(30, pool_size)
        if mode in ("fts", "bm25"):
            ranked = await self.lexical(mode, claim, depth)
        elif mode == "dense":
            ranked = await self.dense(claim, depth)
        else:
            lexical, dense = await asyncio.gather(
                self.lexical(self.settings.hybrid_lexical, claim, depth),
                self.dense(claim, depth),
            )
            ranked = rrf(lexical, dense, self.settings.rrf_k)
        rerank = mode == "hybrid_rerank"
        candidates = await self.repo.candidates(ranked[: pool_size if rerank else k])
        retrieved = perf_counter()
        if rerank and candidates:
            candidates = await self.run_model(self.reranker.rank, claim, candidates)
        result = RetrievalResult(
            mode=mode,
            candidates=candidates[:k],
            retrieval_ms=(retrieved - start) * 1000,
            rerank_ms=(perf_counter() - retrieved) * 1000 if rerank else 0,
        )
        result._pool_ids = [
            doc_id for doc_id, _ in ranked[: pool_size if rerank else k]
        ]
        return result
