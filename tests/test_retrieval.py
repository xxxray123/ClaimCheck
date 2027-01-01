from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.retrieval.bm25 import BM25
from app.retrieval.fusion import rrf
from app.retrieval.service import RetrievalService
from app.schemas import Candidate, RetrievalRequest
from eval.run_eval import metrics, subset


def test_rrf_absent_branch_and_ties():
    assert rrf([], []) == []
    assert rrf([(1, 90)], []) == [(1, 1 / 61)]
    assert rrf([(9, 1), (3, 0)], [(2, 0.9), (3, 0.5)]) == [
        (3, 2 / 62),
        (2, 1 / 61),
        (9, 1 / 61),
    ]


def test_bm25_real_scores_and_no_match():
    bm25 = BM25(
        [(1, "Vitamin supplement"), (2, "air pollution"), (3, "kidney failure")]
    )
    assert bm25.search("VITAMIN.", 5)[0][0] == 1
    assert bm25.search("unrelated", 5) == []


@pytest.mark.parametrize(
    "mode,expected",
    [("fts", 2), ("bm25", 4), ("dense", 3), ("hybrid", 1), ("hybrid_rerank", 3)],
)
async def test_all_modes(mode, expected):
    async def candidates(ranked):
        return [
            Candidate(doc_id=doc_id, title="Title", abstract="Text", score=score)
            for doc_id, score in ranked
        ]

    repo = SimpleNamespace(
        fts=AsyncMock(return_value=[(2, 1), (1, 0.9)]),
        dense=AsyncMock(return_value=[(3, 1), (1, 0.5)]),
        candidates=candidates,
    )
    bm25 = Mock()
    bm25.search.return_value = [(4, 1.2)]
    embedder = Mock()
    embedder.encode.return_value = [[1.0]]
    reranker = Mock()
    reranker.rank.side_effect = lambda _, docs: sorted(docs, key=lambda d: -d.doc_id)
    service = RetrievalService(
        Settings(_env_file=None), repo, bm25, embedder, reranker, None
    )
    result = await service.retrieve(RetrievalRequest(claim="text", mode=mode, top_k=1))
    assert result.candidates[0].doc_id == expected
    assert len(result.candidates) == 1
    assert reranker.rank.call_count == int(mode == "hybrid_rerank")
    assert embedder.encode.call_count == int(
        mode in ("dense", "hybrid", "hybrid_rerank")
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"claim": " "},
        {"claim": "a\0b"},
        {"top_k": True},
        {"top_k": 0},
        {"top_k": 11},
        {"mode": "unknown"},
    ],
)
def test_invalid_request(invalid):
    with pytest.raises(ValidationError):
        RetrievalRequest.model_validate({"claim": "science"} | invalid)


def test_retrieval_metrics():
    assert metrics([4, 5, 1, 2, 3, 7], {5, 7}) == (0.5, 0.5, 1)
    assert metrics([], {4}) == (0, 0, 0)


def test_stratification():
    rows = [{"id": i, "evidence": {"123": [{"label": i % 3}]}} for i in range(300)]
    sample = subset(rows)
    assert len(sample) == len({row["id"] for row in sample}) == 90
    assert sample == subset(rows)
    assert sum(row["id"] % 3 == 1 for row in sample) == 30
