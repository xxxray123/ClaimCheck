"""Run retrieval experiments through the same service used by FastAPI."""

import argparse
import asyncio
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from app.retrieval.bm25 import BM25


def subset(claims, seed=42):
    groups = defaultdict(list)
    for row in claims:
        labels = {item["label"] for items in row["evidence"].values() for item in items}
        groups[tuple(sorted(labels))].append(row)
    rng = random.Random(seed)
    output = []
    for key, group in sorted(groups.items()):
        n = round(90 * len(group) / len(claims))
        output.extend(rng.sample(group, n))
    if len(output) < 90:
        output.extend(
            rng.sample([row for row in claims if row not in output], 90 - len(output))
        )
    return sorted(output[:90], key=lambda row: row["id"])


def metrics(ids, gold):
    hits = [rank for rank, doc_id in enumerate(ids[:5], 1) if doc_id in gold]
    return len(hits) / len(gold), 1 / hits[0] if hits else 0, int(bool(hits))


def summarize(mode, claims, results, latencies):
    return {
        "mode": mode,
        "claims": len(claims),
        "scored": len(results),
        "recall@5": mean(r[0] for r in results),
        "mrr@5": mean(r[1] for r in results),
        "hit@5": mean(r[2] for r in results),
        "p50_ms": median(latencies),
        "p95_ms": quantiles(latencies, n=100, method="inclusive")[94],
        "p99_ms": quantiles(latencies, n=100, method="inclusive")[98],
    }


def local_bm25(claims, papers):
    index = BM25([(p.doc_id, p.text) for p in papers])
    results, latencies = [], []
    for row in claims:
        start = perf_counter()
        ids = [doc_id for doc_id, _ in index.search(row["claim"], 5)]
        latencies.append((perf_counter() - start) * 1000)
        if row["cited_doc_ids"]:
            results.append(metrics(ids, set(row["cited_doc_ids"])))
    return summarize("bm25_local", claims, results, latencies)


async def run(claims, modes):
    from app.main import app
    from app.schemas import RetrievalRequest

    async with app.router.lifespan_context(app):
        service = app.state.retriever
        if service is None:
            raise RuntimeError("Ingest corpus and load models before evaluating")
        for mode in modes:
            exact = mode == "dense_exact"
            service.settings.dense_use_exact_scan = exact
            results, latencies = [], []
            for row in claims:
                body = RetrievalRequest(
                    claim=row["claim"], mode="dense" if exact else mode, top_k=5
                )
                response = await service.retrieve(body)
                gold = set(row["cited_doc_ids"])
                if gold:
                    results.append(
                        metrics([c.doc_id for c in response.candidates], gold)
                    )
                latencies.append(response.retrieval_ms + response.rerank_ms)
            yield summarize(mode, claims, results, latencies)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum new claims to verify. Use 0 with --resume to score checkpoints only.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse successful predictions for the same evaluation",
    )
    parser.add_argument("--local-bm25", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run per-document verification with the configured provider",
    )
    parser.add_argument(
        "--gold", action="store_true", help="Use cited papers directly for verification"
    )
    modes = ["fts", "bm25", "dense", "dense_exact", "hybrid", "hybrid_rerank"]
    parser.add_argument("--modes", nargs="+", choices=modes)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.limit == 0 and not args.resume:
        parser.error("--limit 0 requires --resume to score saved predictions")
    if (args.limit is not None or args.resume) and not (args.verify or args.gold):
        parser.error("--limit and --resume require --verify or --gold")
    if (
        (args.limit is not None or args.resume)
        and not args.gold
        and len(args.modes or []) != 1
    ):
        parser.error(
            "Choose a single verification mode with --modes for a resumable run"
        )
    from app.config import Settings

    path = Settings().data_dir / "claims_dev.jsonl"
    claims = [json.loads(line) for line in path.read_text().splitlines()]
    if len(claims) != 300:
        parser.error("Expected 300 SciFact dev claims")
    if not args.full:
        claims = subset(claims)
    if args.verify or args.gold:
        from eval.verify import evaluate

        if args.local_bm25:
            parser.error("Verification requires the API dependencies")
        if "dense_exact" in (args.modes or []):
            parser.error("The dense_exact experiment is available for retrieval only")
        await evaluate(
            claims,
            ["gold"] if args.gold else args.modes or ["dense", "hybrid_rerank"],
            limit=args.limit,
            resume=args.resume,
        )
        return
    if args.local_bm25:
        from scripts.ingest_scifact import read_corpus

        print(
            json.dumps(local_bm25(claims, read_corpus(path.with_name("corpus.jsonl"))))
        )
        return
    results = Path("eval/results")
    results.mkdir(parents=True, exist_ok=True)
    suffix = "-" + "-".join(args.modes) if args.modes else ""
    with (results / f"retrieval-{len(claims)}{suffix}.jsonl").open("w") as out:
        async for row in run(claims, args.modes or modes):
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
