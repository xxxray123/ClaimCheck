import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import Settings
from app.main import app
from app.schemas import (
    Candidate,
    Document,
    RetrievalResult,
    Sentence,
    TokenUsage,
    VerificationRequest,
)
from app.verification.guardrail import check_document
from app.verification.llm_client import LLMClient, ProviderError
from app.verification.service import VerificationService


def paper(i=1):
    return Document(
        doc_id=i,
        title=f"Study {i}",
        sentences=[
            Sentence(sent_idx=0, text="Original sentence."),
            Sentence(sent_idx=1, text="Conclusion."),
        ],
    )


def answer(doc_id=1, label="SUPPORT", ids=(0,)):
    return json.dumps(
        {
            "doc_id": doc_id,
            "label": label,
            "evidence_sent_ids": list(ids),
            "rationale": "Study result.",
        }
    )


@pytest.mark.parametrize(
    "invalid",
    [
        answer(2),
        answer(ids=[-1]),
        answer(ids=[2]),
        answer(ids=[True]),
        answer(ids=["0"]),
        answer(ids=[]),
        answer(label="CONTRADICT", ids=[]),
        "invalid JSON",
    ],
)
async def test_retry_and_hydration(invalid):
    client = SimpleNamespace(
        predict=AsyncMock(side_effect=[invalid, answer(ids=[1, 1])])
    )
    checked = await check_document(client, "test", paper(), None, 1)
    assert checked.retried
    assert checked.verdict.evidences == [paper().sentences[1]]
    assert client.predict.await_args.args[2]
    assert client.predict.await_count == 2


async def test_bounded_fallback_and_nei():
    client = SimpleNamespace(predict=AsyncMock(return_value=answer(ids=[7])))
    checked = await check_document(client, "test", paper(), None, 1)
    assert checked.verdict.label is None
    assert checked.verdict.evidences == []
    assert checked.verdict.failure == "guardrail"
    assert client.predict.await_count == 2
    assert checked.retried
    single = await check_document(client, "test", paper(), None, 0)
    assert single.verdict.failure == "guardrail"
    assert not single.retried
    client.predict.return_value = answer(label="NOT_ENOUGH_INFO", ids=[77])
    neutral = await check_document(client, "test", paper(), None, 1)
    assert neutral.verdict.evidences == []
    assert neutral.verdict.label == "NOT_ENOUGH_INFO"
    assert not neutral.retried


def make_service(answers):
    settings = Settings(_env_file=None, llm_provider="mock")
    docs = [paper(i + 1) for i in range(len(answers))]
    repo = SimpleNamespace(
        document=AsyncMock(side_effect=lambda i: docs[i - 1]),
        corpus_version=AsyncMock(return_value="hash"),
        log_verification=AsyncMock(),
    )
    result = RetrievalResult(
        mode="bm25",
        candidates=[
            Candidate(doc_id=d.doc_id, title=d.title, abstract="original", score=1)
            for d in docs
        ],
        retrieval_ms=1,
        rerank_ms=0,
    )
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=result))
    cache = SimpleNamespace(get=AsyncMock(return_value=None), set=AsyncMock())
    client = SimpleNamespace(predict=AsyncMock(side_effect=answers))
    return VerificationService(settings, repo, retriever, cache, client)


async def test_mixed_cache_and_request_logging():
    service = make_service([answer(), answer(2, "CONTRADICT")])
    body = VerificationRequest(claim="  Test  ", mode="bm25")
    first = await service.verify(body)
    assert first.claim_verdict == "MIXED"
    assert first.conflict_summary.conflict_detected
    assert first.metadata.guardrail_status == "passed"
    key, stored = service.redis.set.await_args.args
    assert service.redis.set.await_args.kwargs["ex"] == 86400
    service.redis.get.return_value = stored
    second = await service.verify(body)
    assert second.metadata.cache_hit
    assert second.request_id != first.request_id
    assert second.metadata.latency_ms.llm_ms == 0
    assert second.metadata.latency_ms.total_ms > 0
    assert second.metadata.token_usage.input_tokens == 0
    assert service.repo.log_verification.await_count == 2
    service.retriever.retrieve.assert_awaited_once()
    service.repo.corpus_version.return_value = "changed"
    service.redis.get.return_value = None
    service.client.predict.side_effect = [answer(), answer(2)]
    assert (await service.verify(body)).claim_verdict == "SUPPORT"
    assert service.redis.get.await_args.args[0] != key


async def test_provider_outage_api(monkeypatch, api_client):
    service = make_service([TimeoutError()])
    monkeypatch.setattr(app.state, "verifier", service, raising=False)
    result = await api_client.post(
        "/v1/verify", json={"claim": "test", "bypass_cache": True}
    )
    assert result.status_code == 503
    assert result.json()["status"] == "error"
    assert result.json()["claim_verdict"] is None
    service.redis.get.assert_not_awaited()
    service.redis.set.assert_not_awaited()
    service.repo.log_verification.assert_awaited_once()


async def test_partial_and_retry_status():
    service = make_service([ProviderError(), answer(2, "CONTRADICT")])
    result = await service.verify(VerificationRequest(claim="case"))
    assert result.status == "partial_fallback"
    assert result.claim_verdict == "CONTRADICT"
    assert result.metadata.guardrail_status == "fallback"
    service.redis.set.assert_not_awaited()
    service = make_service([answer(ids=[8])])
    service.client.predict.side_effect = [answer(ids=[8]), answer()]
    result = await service.verify(VerificationRequest(claim="case"))
    assert result.metadata.guardrail_status == "retried_passed"
    assert result.metadata.raw_citations == 1
    assert result.metadata.valid_raw_citations == 0


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout, TimeoutError])
async def test_network_error_retries_with_backoff(error, monkeypatch):
    settings = Settings(
        _env_file=None, llm_provider="openai", llm_api_key="test", llm_max_retries=1
    )
    sleep = AsyncMock()
    monkeypatch.setattr("app.verification.llm_client.asyncio.sleep", sleep)
    success = httpx.Response(
        200,
        request=httpx.Request("POST", "https://test.invalid"),
        json={"choices": [{"message": {"content": answer()}}]},
    )
    http = AsyncMock()
    http.post.side_effect = [error("temporary"), success]
    client = LLMClient(settings, http)
    assert await client.predict("claim", paper(), "", TokenUsage()) == answer()
    assert http.post.await_count == 2
    sleep.assert_awaited_once_with(0.25)


@pytest.mark.parametrize("retries", [0, 2])
async def test_network_error_exhausts_retry_budget(retries, monkeypatch):
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_api_key="test",
        llm_max_retries=retries,
    )
    sleep = AsyncMock()
    monkeypatch.setattr("app.verification.llm_client.asyncio.sleep", sleep)
    http = AsyncMock()
    http.post.side_effect = httpx.ConnectError("offline")
    with pytest.raises(ProviderError, match="connection or timeout") as exc:
        await LLMClient(settings, http).predict("claim", paper(), "", TokenUsage())
    assert isinstance(exc.value.__cause__, httpx.ConnectError)
    assert http.post.await_count == retries + 1
    assert sleep.await_count == retries


@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "gemini"])
async def test_transient_status_and_token_accounting(provider, monkeypatch):
    settings = Settings(
        _env_file=None,
        llm_api_key="test",
        llm_provider=provider,
        llm_base_url="https://test.invalid/v1",
    )
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(429)
        assert "[0] Original sentence." in request.content.decode()
        if provider == "gemini":
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": answer()}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 20,
                        "candidatesTokenCount": 5,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": answer()}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LLMClient(settings, http)
        checked = await check_document(client, "claim", paper(), None, 1)
    assert len(attempts) == 2
    assert checked.usage.input_tokens == 20
    assert checked.usage.output_tokens == 5
    assert checked.verdict.label == "SUPPORT"


async def test_gemini_usage_includes_reasoning_and_uses_only_answer_parts():
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_base_url="",
        llm_api_key="test-only",
    )

    def handler(request):
        assert (
            request.url.path == "/v1beta/models/gemini-3.5-flash-lite:generateContent"
        )
        assert request.headers["x-goog-api-key"] == "test-only"
        assert json.loads(request.content)["generationConfig"] == {
            "responseMimeType": "application/json"
        }
        parts = [{"thought": True, "text": "Internal summary"}, {"text": answer()}]
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": parts}}],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 7,
                    "totalTokenCount": 32,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        checked = await check_document(
            LLMClient(settings, http), "claim", paper(), None, 1
        )
    assert checked.verdict.label == "SUPPORT"
    assert checked.usage.input_tokens == 20
    assert checked.usage.output_tokens == 12
    assert not checked.retried


async def test_evaluation_resumes_after_provider_failure_without_repeating_work(
    tmp_path,
):
    from eval.verify import verify_batch

    service = make_service([answer()])
    rows = [{"id": i, "claim": f"Example {i}", "cited_doc_ids": [1]} for i in (1, 2, 3)]

    async def batch(*, resume=True, limit=1):
        return [
            result
            async for _, result in verify_batch(
                service, rows, "gold", tmp_path, limit=limit, resume=resume
            )
        ]

    (first,) = await batch(resume=False)
    assert service.client.predict.await_count == 1
    service.client.predict.side_effect = [ProviderError()]
    with pytest.raises(RuntimeError, match="claim 2"):
        await batch()
    assert len(list(tmp_path.glob("*.json"))) == 1
    service.client.predict.side_effect = [answer(), answer()]
    completed = await batch(limit=2)
    assert len(completed) == 3
    assert completed[0].request_id == first.request_id
    assert service.client.predict.await_count == 4
    assert len(await batch()) == 3
    assert service.client.predict.await_count == 4
    service.settings.prompt_version = "new-prompt"
    assert await batch(limit=0) == []
    assert service.client.predict.await_count == 4
    service.client.predict.side_effect = [answer()]
    assert len(await batch()) == 1
    assert service.client.predict.await_count == 5


async def test_quota_pause_stops_retries_and_queued_requests():
    import asyncio

    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_api_key="test",
        llm_base_url="https://test.invalid/v1beta",
        llm_max_concurrency=1,
        llm_max_retries=2,
    )
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LLMClient(settings, http)
        client.pause_on_rate_limit = True
        checks = await asyncio.gather(
            *(check_document(client, "claim", paper(i), None, 1) for i in range(1, 6))
        )
    assert len(calls) == 1
    assert all(check.verdict.failure == "system" for check in checks)
