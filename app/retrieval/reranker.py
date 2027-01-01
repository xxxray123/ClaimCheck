from threading import Lock

from app.config import Settings


class ClaimTooLong(ValueError):
    pass


class Reranker:
    def __init__(self, settings: Settings):
        from sentence_transformers import CrossEncoder

        self.encoder = CrossEncoder(settings.reranker_model)
        self.max_tokens = settings.reranker_max_tokens
        self.encoder.tokenizer.truncation_side = "right"
        self.encoder.model.eval()
        self._lock = Lock()

    def rank(self, claim, candidates):
        # Fast tokenizers mutate padding and truncation settings during encoding.
        with self._lock:
            return self._rank(claim, candidates)

    def _rank(self, claim, candidates):
        import torch

        tokenizer = self.encoder.tokenizer
        claim_len = len(
            tokenizer.encode(claim, add_special_tokens=False, verbose=False)
        )
        if (
            claim_len + tokenizer.num_special_tokens_to_add(pair=True)
            >= self.max_tokens
        ):
            raise ClaimTooLong("Claim exceeds the reranker token budget")
        with torch.inference_mode():
            for start in range(0, len(candidates), 16):
                batch = candidates[start : start + 16]
                inputs = tokenizer(
                    [claim] * len(batch),
                    [f"{doc.title}. {doc.abstract}" for doc in batch],
                    truncation="only_second",
                    max_length=self.max_tokens,
                    padding=True,
                    return_tensors="pt",
                ).to(self.encoder.model.device)
                scores = (
                    self.encoder.model(**inputs).logits.flatten().sigmoid().tolist()
                )
                for doc, score in zip(batch, scores, strict=True):
                    doc.rerank_score = score
        return sorted(candidates, key=lambda doc: doc.rerank_score, reverse=True)
