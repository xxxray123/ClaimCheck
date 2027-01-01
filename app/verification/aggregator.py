from collections import Counter

from app.schemas import ConflictSummary, DocumentVerdict


def aggregate(verdicts: list[DocumentVerdict]):
    counts = Counter(doc.label for doc in verdicts)
    summary = ConflictSummary(
        support_count=counts["SUPPORT"],
        contradict_count=counts["CONTRADICT"],
        not_enough_info_count=counts["NOT_ENOUGH_INFO"],
        conflict_detected=bool(counts["SUPPORT"] and counts["CONTRADICT"]),
    )
    if summary.conflict_detected:
        return "MIXED", summary
    if summary.support_count:
        return "SUPPORT", summary
    if summary.contradict_count:
        return "CONTRADICT", summary
    if counts[None]:
        return None, summary
    return "NOT_ENOUGH_INFO", summary
