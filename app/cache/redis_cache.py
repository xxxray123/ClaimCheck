import hashlib
import json
import logging

from pydantic import ValidationError
from redis.exceptions import RedisError

from app.schemas import VerificationResult

logger = logging.getLogger(__name__)


def cache_key(body, mode, settings, version):
    values = [
        " ".join(body.claim.split()),
        mode,
        body.top_k,
        version,
        settings.corpus_version,
        settings.prompt_version,
        settings.max_guardrail_retries,
        settings.embedding_max_tokens,
        settings.embedding_model,
        settings.llm_provider,
        settings.llm_model,
        settings.llm_base_url,
        settings.hybrid_lexical,
        settings.rrf_k,
        settings.dense_use_exact_scan,
        settings.reranker_model,
        settings.reranker_max_tokens,
    ]
    return (
        "claimcheck:verify:" + hashlib.sha256(json.dumps(values).encode()).hexdigest()
    )


async def read_cache(redis, key):
    try:
        payload = await redis.get(key)
        if payload:
            result = VerificationResult.model_validate_json(payload)
            if result.status == "ok":
                return result
    except (RedisError, ValidationError):
        logger.warning("Verification cache read failed")
    return None


async def write_cache(redis, key, result, ttl):
    try:
        await redis.set(key, result.model_dump_json(), ex=ttl)
    except RedisError:
        logger.warning("Verification cache write failed")
