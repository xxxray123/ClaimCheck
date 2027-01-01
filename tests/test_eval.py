from types import SimpleNamespace

import pytest

from app.schemas import DocumentVerdict, Sentence, TokenUsage
from eval.compare import paired_f1
from eval.error_analysis import diagnose
from eval.scifact_metrics import cited_stance, report, score_claim
from eval.verify import summarize_usage
from scripts.ingest_scifact import Paper


def example(indices, label="SUPPORT"):
    paper = Paper(doc_id=3, title="Title", abstract=["zero", "one", "two", "three"])
    gold = {
        "evidence": {
            "3": [
                {"label": "SUPPORT", "sentences": [1, 2]},
                {"label": "SUPPORT", "sentences": [3]},
            ]
        }
    }
    doc = DocumentVerdict(
        doc_id=3,
        title=paper.title,
        label=label,
        rationale="Reason",
        evidences=[Sentence(sent_idx=i, text=paper.abstract[i]) for i in indices],
    )
    result = SimpleNamespace(
        document_verdicts=[doc],
        _pool_ids=[3],
        metadata=SimpleNamespace(
            raw_citations=len(indices), valid_raw_citations=len(indices)
        ),
    )
    return gold, result, {3: paper}


@pytest.mark.parametrize(
    "ids,selection,abstract",
    [([1], 0, 0), ([1, 2], 2, 1), ([3], 1, 1), ([0, 1, 2], 2, 1), ([0, 1, 3, 2], 3, 1)],
)
def test_evidence_alternatives_and_complete_sets(ids, selection, abstract):
    gold, result, papers = example(ids)
    counts = score_claim(gold, result, papers)
    assert counts["selection"] == selection
    assert counts["rationalized"] == abstract
    assert counts["gold_sents"] == 3
    assert report(counts)["final_citations"]["invalid"] == 0


def test_evidence_cap_and_label_errors():
    gold, result, papers = example([0, 1, 2, 3])
    gold["evidence"]["3"] = gold["evidence"]["3"][1:]
    counts = score_claim(gold, result, papers)
    assert counts["rationalized"] == 0
    assert counts["selection"] == 1
    assert counts["label_only"] == 1
    assert diagnose(gold, result) == {3: "evidence"}
    gold, result, papers = example([1, 2], "CONTRADICT")
    counts = score_claim(gold, result, papers)
    assert counts["selection_label"] == 0
    assert counts["selection"] == 2
    assert diagnose(gold, result) == {3: "stance"}


def test_retrieval_and_reranking_attribution():
    gold, result, _ = example([])
    result.document_verdicts = []
    assert diagnose(gold, result) == {3: "reranking"}
    result._pool_ids = []
    assert diagnose(gold, result) == {3: "retrieval"}
    assert diagnose({"evidence": {}}, result) == {}


def test_cited_stance_keeps_failed_predictions_in_recall_denominator():
    gold, result, _ = example([1, 2])
    gold["cited_doc_ids"] = [3, 4, 4]
    assert cited_stance(gold, result)["expected_NOT_ENOUGH_INFO"] == 1
    scores = report(cited_stance(gold, result))["cited_stance"]
    assert scores["SUPPORT"]["f1"] == 1
    assert scores["NOT_ENOUGH_INFO"]["recall"] == 0
    result.document_verdicts[0].label = "NOT_ENOUGH_INFO"
    assert cited_stance(gold, result)["correct_NOT_ENOUGH_INFO"] == 0
    result.document_verdicts[0].label = None
    assert cited_stance(gold, result)["predicted_NOT_ENOUGH_INFO"] == 0


def test_split_usage_preserves_unpriced_tokens():
    first = TokenUsage(input_tokens=20, output_tokens=10, estimated_cost_usd=0.001)
    second = TokenUsage(input_tokens=15, output_tokens=6, estimated_cost_usd=0.002)
    assert summarize_usage([first, second], fixture=False) == {
        "input_tokens": 35,
        "output_tokens": 16,
        "estimated_cost_usd": 0.003,
        "estimated_usd_per_1000": 1.5,
    }
    assert summarize_usage([first], fixture=True)["estimated_cost_usd"] is None
    second.estimated_cost_usd = None
    summary = summarize_usage([first, second], fixture=False)
    assert summary["estimated_cost_usd"] is None
    assert summary["estimated_usd_per_1000"] is None
    assert summary["output_tokens"] == 16


def test_bootstrap_pairs_whole_claims_and_recomputes_micro_f1():
    # Each row contains the two hit counts and the two F1 denominators.
    pairs = [(1, 1, 2, 2), (0, 1, 1, 2), (0, 0, 0, 0)]
    result = paired_f1(pairs, draws=500)
    assert result["delta"] == pytest.approx(1 - 2 / 3)
    assert result["ci95"] == [0, 1]
    identical = [(1, 1, 2, 2), (0, 0, 3, 3)]
    assert paired_f1(identical, draws=200)["ci95"] == [0, 0]
