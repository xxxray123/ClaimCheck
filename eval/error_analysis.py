"""Attribute retrieval and verification errors per claim and paper."""


def diagnose(row, result):
    gold = {int(doc_id): entries for doc_id, entries in row["evidence"].items()}
    predicted = {doc.doc_id: doc for doc in result.document_verdicts}
    causes = {}
    for doc_id in sorted(set(gold) | set(predicted)):
        doc = predicted.get(doc_id)
        groups = gold.get(doc_id, [])
        if doc is None:
            causes[doc_id] = "reranking" if doc_id in result._pool_ids else "retrieval"
        elif doc.failure:
            causes[doc_id] = doc.failure
        elif not groups:
            if doc.label != "NOT_ENOUGH_INFO":
                causes[doc_id] = "stance"
        else:
            ids = [s.sent_idx for s in doc.evidences[:3]]
            covered = [g for g in groups if set(g["sentences"]).issubset(ids)]
            if not covered:
                causes[doc_id] = "evidence"
            elif not any(g["label"] == doc.label for g in covered):
                causes[doc_id] = "stance"
    return causes
