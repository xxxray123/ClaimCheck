import asyncio
from time import perf_counter
from uuid import uuid4

from app.cache.redis_cache import cache_key, read_cache, write_cache
from app.schemas import (
    Latency,
    Metadata,
    RetrievalRequest,
    TokenUsage,
    VerificationResult,
)
from app.verification.aggregator import aggregate
from app.verification.guardrail import check_document


class VerificationService:
    def __init__(self, settings, repo, retriever, redis, client):
        self.settings = settings
        self.repo = repo
        self.retriever = retriever
        self.redis = redis
        self.client = client

    async def verify(self, body, *, gold_ids=None):
        start = perf_counter()
        mode = body.mode or self.settings.default_retrieval_mode
        request_id = uuid4()
        key = None
        if not body.bypass_cache and gold_ids is None:
            key = cache_key(body, mode, self.settings, await self.repo.corpus_version())
            cached = await read_cache(self.redis, key)
            if cached:
                cached.request_id = request_id
                cached.claim = body.claim
                cached.metadata.cache_hit = True
                cached.metadata.token_usage = TokenUsage(estimated_cost_usd=0)
                cached.metadata.latency_ms = Latency(
                    total_ms=(perf_counter() - start) * 1000
                )
                await self.repo.log_verification(cached)
                return cached

        latency = Latency()
        if gold_ids is None:
            retrieved = await self.retriever.retrieve(
                RetrievalRequest(claim=body.claim, mode=mode, top_k=body.top_k)
            )
            latency.retrieval_ms = retrieved.retrieval_ms
            latency.rerank_ms = retrieved.rerank_ms
            scores = {item.doc_id: item.rerank_score for item in retrieved.candidates}
        else:
            scores = dict.fromkeys(gold_ids)
        docs = await asyncio.gather(*(self.repo.document(doc_id) for doc_id in scores))
        if any(doc is None for doc in docs):
            raise RuntimeError("Retrieved paper missing from the active corpus")
        llm_start = perf_counter()
        checks = await asyncio.gather(
            *(
                check_document(
                    self.client,
                    body.claim,
                    doc,
                    scores[doc.doc_id],
                    self.settings.max_guardrail_retries,
                )
                for doc in docs
            )
        )
        latency.llm_ms = (perf_counter() - llm_start) * 1000
        verdicts = [item.verdict for item in checks]
        verdict, summary = aggregate(verdicts)
        status, guardrail = "ok", "passed"
        if verdicts and all(doc.failure == "system" for doc in verdicts):
            status, guardrail = "error", "error"
        elif any(doc.failure for doc in verdicts):
            status, guardrail = "partial_fallback", "fallback"
        elif any(item.retried for item in checks):
            guardrail = "retried_passed"

        usage = TokenUsage(
            input_tokens=sum(item.usage.input_tokens for item in checks),
            output_tokens=sum(item.usage.output_tokens for item in checks),
        )
        s = self.settings
        if s.llm_provider == "mock" or not docs:
            usage.estimated_cost_usd = 0
        elif (
            s.llm_input_usd_per_million is not None
            and s.llm_output_usd_per_million is not None
        ):
            usage.estimated_cost_usd = (
                usage.input_tokens * s.llm_input_usd_per_million
                + usage.output_tokens * s.llm_output_usd_per_million
            ) / 1_000_000
        latency.total_ms = (perf_counter() - start) * 1000
        result = VerificationResult(
            request_id=request_id,
            status=status,
            claim=body.claim,
            claim_verdict=verdict,
            conflict_summary=summary,
            document_verdicts=verdicts,
            metadata=Metadata(
                llm_provider=s.llm_provider,
                llm_model=s.llm_model if s.llm_provider != "mock" else "fixture",
                retrieval_mode=mode,
                top_k=body.top_k,
                guardrail_status=guardrail,
                token_usage=usage,
                latency_ms=latency,
                raw_citations=sum(i.raw for i in checks),
                valid_raw_citations=sum(i.valid for i in checks),
            ),
        )
        result._pool_ids = retrieved._pool_ids if gold_ids is None else list(scores)
        if gold_ids is None:
            await self.repo.log_verification(result)
            if status == "ok" and key:
                await write_cache(self.redis, key, result, s.cache_ttl_sec)
        return result
