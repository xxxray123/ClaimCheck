from collections import defaultdict


def rrf(lexical, dense, k=60):
    scores = defaultdict(float)
    for branch in (lexical, dense):
        for rank, (doc_id, _) in enumerate(branch, start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
