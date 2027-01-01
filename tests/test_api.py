from types import SimpleNamespace
from unittest.mock import AsyncMock

from redis.exceptions import ConnectionError

from app.main import app
from app.schemas import Document, DocumentVerdict, RetrievalResult, Sentence


async def test_workspace_and_saved_evidence(api_client):
    home = await api_client.get("/")
    assert home.status_code == 200
    assert home.headers["content-type"].startswith("text/html")
    for asset in ("workspace.js", "style.css", "helix.webp", "icons.svg"):
        assert (await api_client.get(f"/assets/{asset}")).is_success

    data = (await api_client.get("/assets/examples.json")).json()
    assert data["examples"]
    for example in data["examples"]:
        for mode in ("dense", "hybrid_rerank"):
            saved = example[mode]
            assert saved["metadata"]["retrieval_mode"] == mode
            assert len(saved["document_verdicts"]) == 5
            for paper in saved["document_verdicts"]:
                doc = DocumentVerdict.model_validate(paper)
                abstract = data["abstracts"][str(doc.doc_id)]
                for sentence in doc.evidences:
                    assert 0 <= sentence.sent_idx < len(abstract)
                    assert abstract[sentence.sent_idx] == sentence.text


async def test_document_and_retrieval(monkeypatch, api_client):
    doc = Document(
        doc_id=42, title="A", sentences=[Sentence(sent_idx=0, text="Original.")]
    )
    repo = SimpleNamespace(document=AsyncMock(side_effect=[doc, None]))
    result = RetrievalResult(mode="fts", candidates=[], retrieval_ms=1, rerank_ms=0)
    service = SimpleNamespace(retrieve=AsyncMock(return_value=result))
    monkeypatch.setattr(app.state, "repo", repo, raising=False)
    monkeypatch.setattr(app.state, "retriever", service, raising=False)
    assert (await api_client.get("/v1/documents/42")).json() == doc.model_dump()
    assert (await api_client.get("/v1/documents/77")).status_code == 404
    response = await api_client.post(
        "/v1/retrieve", json={"claim": "example", "mode": "fts"}
    )
    assert response.json() == result.model_dump()
    assert (
        await api_client.post("/v1/retrieve", json={"claim": " "})
    ).status_code == 422
    service.retrieve.assert_awaited_once()


async def test_dependencies_down(monkeypatch, api_client):
    from unittest.mock import Mock

    from psycopg_pool import PoolTimeout

    repo = SimpleNamespace(
        pool=SimpleNamespace(connection=Mock(side_effect=PoolTimeout()))
    )
    redis = SimpleNamespace(ping=AsyncMock(side_effect=ConnectionError()))
    for key, value in (("repo", repo), ("redis", redis), ("retriever", None)):
        monkeypatch.setattr(app.state, key, value, raising=False)
    response = await api_client.get("/v1/health")
    assert response.status_code == 503
    assert not response.json()["models_loaded"]
    assert (
        await api_client.post("/v1/retrieve", json={"claim": "test"})
    ).status_code == 503
