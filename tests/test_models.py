"""Exercise the shared fast tokenizers under real concurrent model inference."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.config import Settings
from app.retrieval.embedder import Embedder
from app.retrieval.reranker import Reranker
from app.schemas import Candidate


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_MODELS") != "1", reason="Requires cached BGE and MiniLM weights"
)
async def test_parallel_encoding_and_reranking():
    settings = Settings()
    with ThreadPoolExecutor(max_workers=2) as workers:
        loop = asyncio.get_running_loop()
        embedder = await loop.run_in_executor(workers, Embedder, settings)
        reranker = await loop.run_in_executor(workers, Reranker, settings)

        async def query(i):
            claim = f"Exercise lowers blood pressure in group {i}."
            hits = [
                Candidate(
                    doc_id=j + 1,
                    title="Study",
                    abstract="Exercise lowers blood pressure. " * (2 + j * 40),
                    score=1,
                )
                for j in range(3)
            ]
            vector, ranked = await asyncio.gather(
                loop.run_in_executor(workers, embedder.encode, [claim]),
                loop.run_in_executor(workers, reranker.rank, claim, hits),
            )
            assert len(vector[0]) == 384
            assert {doc.doc_id for doc in ranked} == {1, 2, 3}
            assert all(doc.rerank_score is not None for doc in ranked)

        await asyncio.gather(*(query(i) for i in range(8)))
