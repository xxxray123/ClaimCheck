import logging
from threading import Lock

from app.config import Settings

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, settings: Settings):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(settings.embedding_model)
        self._lock = Lock()
        if self.model.get_embedding_dimension() != 384:
            raise ValueError("Expected a 384-dimensional embedding model")
        self.model.max_seq_length = settings.embedding_max_tokens
        self.model.tokenizer.truncation_side = "right"

    def encode(self, texts: list[str]) -> list[list[float]]:
        # Avoid overlapping calls that reconfigure the shared fast tokenizer.
        with self._lock:
            return self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist()

    def encode_documents(self, ids: list[int], texts: list[str]):
        lengths = self.model.tokenizer(
            texts, truncation=False, return_length=True, verbose=False
        )["length"]
        truncated = 0
        for doc_id, length in zip(ids, lengths, strict=True):
            if length > self.model.max_seq_length:
                logger.info("Truncated doc_id=%d tokens=%d", doc_id, length)
                truncated += 1
        return self.encode(texts), truncated
