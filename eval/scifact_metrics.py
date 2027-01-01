"""SciFact micro averages for the structured predictions emitted by ClaimCheck.

Scoring conventions follow the AllenAI reference evaluator in
verisci/evaluate/lib/metrics.py. Abstract evidence uses the first three
predicted sentences. Sentence selection gives credit only for complete sets.
"""

from collections import Counter

from app.schemas import VerificationResult


def precision_recall_f1(correct, predicted, relevant):
    precision = correct / predicted if predicted else 0
    recall = correct / relevant if relevant else 0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * correct / (predicted + relevant) if predicted + relevant else 0,
    }


def score_claim(gold, result: VerificationResult, papers):
    counts = Counter()
    evidence = {int(key): entries for key, entries in gold["evidence"].items()}
    counts["gold_docs"] = len(evidence)
    counts["gold_sents"] = sum(
        len(item["sentences"]) for items in evidence.values() for item in items
    )
    counts["raw"] = result.metadata.raw_citations
    counts["valid_raw"] = result.metadata.valid_raw_citations
    seen = set()
    for doc in result.document_verdicts:
        if doc.doc_id in seen:
            raise ValueError(f"Duplicate prediction for doc_id={doc.doc_id}")
        seen.add(doc.doc_id)
        paper = papers.get(doc.doc_id)
        predicted = [sentence.sent_idx for sentence in doc.evidences]
        counts["final"] += len(predicted)
        counts["valid_final"] += sum(
            paper is not None
            and 0 <= item.sent_idx < len(paper.abstract)
            and paper.abstract[item.sent_idx] == item.text
            for item in doc.evidences
        )
        if doc.label is None or doc.label == "NOT_ENOUGH_INFO":
            continue
        counts["pred_docs"] += 1
        counts["pred_sents"] += len(predicted)
        alternatives = evidence.get(doc.doc_id, [])
        correct_label = any(doc.label == item["label"] for item in alternatives)
        counts["label_only"] += int(correct_label)
        counts["rationalized"] += int(
            any(
                doc.label == item["label"]
                and set(item["sentences"]).issubset(predicted[:3])
                for item in alternatives
            )
        )
        for sent_idx in set(predicted):
            complete = [
                item
                for item in alternatives
                if sent_idx in item["sentences"]
                and set(item["sentences"]).issubset(predicted)
            ]
            counts["selection"] += int(bool(complete))
            counts["selection_label"] += int(
                any(doc.label == item["label"] for item in complete)
            )
    return counts


def cited_stance(gold, result):
    """Score only the cited-paper experiment, where every pair is labeled."""
    counts = Counter()
    predictions = {doc.doc_id: doc.label for doc in result.document_verdicts}
    # Claim 1245 cites the same paper twice. Each claim-paper pair gets one vote.
    for doc_id in set(gold["cited_doc_ids"]):
        groups = gold["evidence"].get(str(doc_id), [])
        expected = groups[0]["label"] if groups else "NOT_ENOUGH_INFO"
        actual = predictions.get(doc_id)
        counts["expected_" + expected] += 1
        if actual is not None:
            counts["predicted_" + actual] += 1
            counts["correct_" + actual] += int(actual == expected)
    return counts


def report(counts):
    scores = {}
    for name, key, unit in [
        ("abstract_label_only", "label_only", "docs"),
        ("abstract_rationalized", "rationalized", "docs"),
        ("sentence_selection", "selection", "sents"),
        ("sentence_label", "selection_label", "sents"),
    ]:
        scores[name] = precision_recall_f1(
            counts[key], counts["pred_" + unit], counts["gold_" + unit]
        )
    if any(key.startswith("expected_") for key in counts):
        scores["cited_stance"] = {
            label: precision_recall_f1(
                counts["correct_" + label],
                counts["predicted_" + label],
                counts["expected_" + label],
            )
            for label in ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
        }
    for stage in ("raw", "final"):
        total = counts[stage]
        valid = counts["valid_" + stage]
        scores[stage + "_citations"] = {
            "total": total,
            "invalid": total - valid,
            "valid_fraction": valid / total if total else None,
        }
    return scores
