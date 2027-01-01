"""Evaluation driver for live retrieval and the cited-document upper bound."""

import json
from collections import Counter
from math import fsum
from pathlib import Path
from time import perf_counter

from app.cache.redis_cache import cache_key
from app.config import Settings
from app.schemas import VerificationRequest, VerificationResult
from eval.error_analysis import diagnose
from eval.load_test import distribution, hardware
from eval.scifact_metrics import cited_stance, report, score_claim
from scripts.ingest_scifact import read_corpus


def summarize_usage(records, *, fixture):
    """Report the full split, including answers loaded from checkpoints."""
    costs = [record.estimated_cost_usd for record in records]
    total = None if fixture or None in costs else fsum(costs)
    return {
        "input_tokens": sum(record.input_tokens for record in records),
        "output_tokens": sum(record.output_tokens for record in records),
        "estimated_cost_usd": total,
        "estimated_usd_per_1000": None
        if total is None or not records
        else total * 1000 / len(records),
    }


async def verify_batch(verifier, claims, mode, folder, *, limit, resume):
    """Persist completed claims before moving on, even if a later call fails."""
    settings = verifier.settings
    version = await verifier.repo.corpus_version()
    gold = mode == "gold"
    used = 0
    for row in claims:
        body = VerificationRequest(
            claim=row["claim"], mode=None if gold else mode, top_k=5, bypass_cache=True
        )
        ids = row["cited_doc_ids"] if gold else None
        fingerprint = cache_key(body, mode, settings, version).split(":")[-1]
        target = folder / f"{row['id']}-{fingerprint}.json"
        if resume and target.exists():
            saved = json.loads(target.read_text(encoding="utf-8"))
            if saved["gold_ids"] != ids:
                raise RuntimeError("Cited papers changed. Start a new evaluation.")
            result = VerificationResult.model_validate(saved["response"])
            result._pool_ids = saved["pool"]
        else:
            if limit is not None and used >= limit:
                return
            result = await verifier.verify(body, gold_ids=ids)
            used += 1
            if any(doc.failure == "system" for doc in result.document_verdicts):
                raise RuntimeError(
                    f"Provider failure at claim {row['id']}. Evaluation paused. "
                    "Check the project quota and use --resume to retry the unfinished claim."
                )
            record = {
                "gold_ids": ids,
                "response": result.model_dump(mode="json"),
                "pool": result._pool_ids,
            }
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(record) + "\n", encoding="utf-8")
            temporary.replace(target)
        yield row, result


async def evaluate(claims, modes, *, limit=None, resume=False):
    from app.main import app

    settings = Settings()
    if (
        settings.llm_provider not in ("mock", "openai_compatible")
        and not settings.llm_api_key.get_secret_value()
    ):
        raise RuntimeError(
            "Configure LLM_API_KEY or select LLM_PROVIDER=mock for a smoke test"
        )
    host = hardware()
    papers = {
        paper.doc_id: paper for paper in read_corpus(settings.data_dir / "corpus.jsonl")
    }
    folder = Path("eval/results")
    folder.mkdir(parents=True, exist_ok=True)
    async with app.router.lifespan_context(app):
        verifier = app.state.verifier
        if verifier is None:
            raise RuntimeError("Corpus or retrieval models unavailable")
        verifier.client.pause_on_rate_limit = limit is not None or resume
        for mode in modes:
            counts, errors, statuses = Counter(), Counter(), Counter()
            coverage = Counter()
            usage = []
            latencies = []
            mixed_ids = []
            start = perf_counter()
            name = f"verify-{settings.llm_provider}-{mode}-{len(claims)}"
            workdir = folder / "checkpoints" / name
            workdir.mkdir(parents=True, exist_ok=True)
            partial = workdir / "predictions.jsonl"
            with partial.open("w", encoding="utf-8") as out:
                async for row, response in verify_batch(
                    verifier, claims, mode, workdir, limit=limit, resume=resume
                ):
                    counts.update(score_claim(row, response, papers))
                    if mode == "gold":
                        counts.update(cited_stance(row, response))
                    annotated = {int(key) for key in row["evidence"]}
                    selected = {doc.doc_id for doc in response.document_verdicts}
                    pool = set(response._pool_ids)
                    coverage["annotated"] += len(annotated)
                    coverage["selected"] += len(annotated & selected)
                    coverage["missed_in_retrieval"] += len(annotated - pool)
                    coverage["removed_by_reranking"] += len(
                        (annotated & pool) - selected
                    )
                    statuses[response.status] += 1
                    causes = diagnose(row, response)
                    errors.update(causes.values())
                    usage.append(response.metadata.token_usage)
                    latencies.append(response.metadata.latency_ms)
                    if response.conflict_summary.conflict_detected:
                        mixed_ids.append(row["id"])
                    print(
                        json.dumps(
                            {
                                "id": row["id"],
                                "pool": response._pool_ids,
                                "errors": causes,
                                "response": response.model_dump(mode="json"),
                            }
                        ),
                        file=out,
                        flush=True,
                    )
            if len(latencies) != len(claims):
                if limit == 0:
                    raise RuntimeError(
                        f"Found matching checkpoints for {len(latencies)}/{len(claims)} "
                        "claims. Scoring requires the entire split."
                    )
                print(
                    f"Checkpointed {len(latencies)}/{len(claims)} claims. Continue with --resume."
                )
                return
            partial.replace(folder / (name + ".jsonl"))
            duration = perf_counter() - start
            fixture = settings.llm_provider == "mock"
            summary = {
                "hardware": host,
                "concurrency": None if resume else 1,
                "rps": None if resume else len(claims) / duration,
                "stages": {
                    stage: distribution([getattr(t, stage) for t in latencies])
                    for stage in ("retrieval_ms", "rerank_ms", "llm_ms", "total_ms")
                },
                "mixed_claim_ids_for_review": mixed_ids,
                "fixture_run": fixture,
                "mode": mode,
                "provider": settings.llm_provider,
                "model": "fixture" if fixture else settings.llm_model,
                "claims": len(claims),
                "statuses": statuses,
                "annotated_document_coverage": coverage,
                "error_counts": None if fixture else errors,
                "quality": None if fixture else report(counts),
                **summarize_usage(usage, fixture=fixture),
            }
            (folder / (name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary), flush=True)
