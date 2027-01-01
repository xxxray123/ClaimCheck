import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


class BM25:
    def __init__(self, rows):
        self.ids = [doc_id for doc_id, _ in rows]
        self.index = (
            BM25Okapi([tokenize(abstract) for _, abstract in rows]) if rows else None
        )

    def search(self, claim, n):
        if self.index is None:
            return []
        scores = self.index.get_scores(tokenize(claim))
        matches = [
            (doc_id, float(score))
            for doc_id, score in zip(self.ids, scores)
            if score > 0
        ]
        return sorted(matches, key=lambda pair: (-pair[1], pair[0]))[:n]
