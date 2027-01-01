"""Compare dense and reranked SciFact predictions without calling the provider."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from app.config import Settings
from app.schemas import VerificationResult
from eval.run_eval import metrics
from eval.scifact_metrics import score_claim
from scripts.ingest_scifact import read_corpus


def load_results(path, claims, mode):
    results = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            key = item["id"]
            result = VerificationResult.model_validate(item["response"])
            meta = result.metadata
            if (
                key in results
                or key not in claims
                or claims[key]["claim"] != result.claim
            ):
                raise ValueError(f"Unmatched or duplicate claim {key} in {path}")
            if (
                meta.retrieval_mode != mode
                or len({doc.doc_id for doc in result.document_verdicts}) != 5
            ):
                raise ValueError(f"Expected five {mode} papers for claim {key}")
            if any(doc.failure == "system" for doc in result.document_verdicts):
                raise ValueError(f"Provider failure for claim {key}")
            results[key] = result
    if results.keys() != claims.keys():
        raise ValueError(f"Incomplete split in {path}")
    return results


def paired_f1(pairs, draws=10000, seed=42):
    """Resample whole claims together and recompute both micro F1 scores."""

    def f1(correct, denominator):
        return 2 * correct / denominator if denominator else 0.0

    def delta(rows):
        left, right, left_total, right_total = map(sum, zip(*rows))
        return f1(right, right_total) - f1(left, left_total)

    rng = Random(seed)
    differences = [delta(rng.choices(pairs, k=len(pairs))) for _ in range(draws)]
    cuts = quantiles(differences, n=40, method="inclusive")
    return {
        "delta": delta(pairs),
        "ci95": [cuts[0], cuts[-1]],
        "draws": draws,
        "seed": seed,
    }


def compare(claims, papers, dense, hybrid):
    overlap = Counter()
    pairs = []
    recalls = {"dense": [], "hybrid_rerank": []}
    for key, claim in claims.items():
        left, right = dense[key], hybrid[key]
        counts = []
        labels = []
        annotated = set(map(int, claim["evidence"]))
        for mode, result in (("dense", left), ("hybrid_rerank", right)):
            scores = score_claim(claim, result, papers)
            counts.append(scores)
            ids = {doc.doc_id: doc.label for doc in result.document_verdicts}
            labels.append(ids)
            if claim["cited_doc_ids"]:
                recalls[mode].append(metrics(list(ids), set(claim["cited_doc_ids"]))[0])
        a, b = labels
        shared = a.keys() & b.keys()
        overlap["shared_pairs"] += len(shared)
        overlap["different_labels_on_shared_pairs"] += sum(a[d] != b[d] for d in shared)
        overlap["one_abstention_on_shared_pairs"] += sum(
            (a[d] is None) != (b[d] is None) for d in shared
        )
        overlap["same_top_five_set"] += int(a.keys() == b.keys())
        overlap["annotated_both"] += len(annotated & shared)
        overlap["annotated_dense_only"] += len(annotated & (a.keys() - b.keys()))
        overlap["annotated_rerank_only"] += len(annotated & (b.keys() - a.keys()))
        overlap["annotated_neither"] += len(annotated - a.keys() - b.keys())
        first, second = counts
        pairs.append(
            (
                first["rationalized"],
                second["rationalized"],
                first["pred_docs"] + first["gold_docs"],
                second["pred_docs"] + second["gold_docs"],
            )
        )
    return {
        "claims": len(claims),
        "recall_at_5": {name: mean(values) for name, values in recalls.items()},
        "overlap": overlap,
        "hybrid_minus_dense_abstract_rationalized_f1": paired_f1(pairs),
    }


def main():
    settings = Settings()
    root = Path("eval/results")
    claims = {
        row["id"]: row
        for row in map(
            json.loads,
            (settings.data_dir / "claims_dev.jsonl").read_text().splitlines(),
        )
    }
    if len(claims) != 300:
        raise ValueError("Expected all 300 distinct development claims")
    papers = {p.doc_id: p for p in read_corpus(settings.data_dir / "corpus.jsonl")}
    runs = []
    for mode in ("dense", "hybrid_rerank"):
        path = root / f"verify-{settings.llm_provider}-{mode}-300.jsonl"
        runs.append(load_results(path, claims, mode))
    models = {
        (r.metadata.llm_provider, r.metadata.llm_model)
        for run in runs
        for r in run.values()
    }
    if len(models) != 1 or next(iter(models))[0] != settings.llm_provider:
        raise ValueError("Both runs must use the same verifier")
    comparison = compare(claims, papers, *runs)
    comparison["provider"], comparison["model"] = models.pop()
    output = json.dumps(comparison, indent=2) + "\n"
    (root / f"compare-{settings.llm_provider}-300.json").write_text(
        output, encoding="utf-8"
    )
    print(output, end="")


if __name__ == "__main__":
    main()
