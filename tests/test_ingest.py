import json
from threading import Lock
from unittest.mock import Mock

import pytest

from app.retrieval.embedder import Embedder
from scripts.ingest_scifact import read_corpus


def test_read_preserves_coordinates_and_rejects_duplicates(tmp_path):
    path = tmp_path / "corpus.jsonl"
    row = {"doc_id": 7, "title": "Alpha", "abstract": ["First.", "  Second.", "First."]}
    path.write_text(json.dumps(row) + "\n")
    (doc,) = read_corpus(path)
    assert doc.abstract == row["abstract"]
    assert doc.text == "First.   Second. First."
    with path.open("a") as out:
        print(json.dumps(row), file=out)
    with pytest.raises(ValueError, match="Duplicate"):
        read_corpus(path)


def test_embedding_truncation_boundary(caplog):
    embedder = Embedder.__new__(Embedder)
    embedder._lock = Lock()
    embedder.model = Mock(max_seq_length=512)
    embedder.model.tokenizer.return_value = {"length": [512, 513]}
    embedder.model.encode.return_value.tolist.return_value = [[1], [2]]
    with caplog.at_level("INFO"):
        vectors, count = embedder.encode_documents([4, 5], ["first", "second"])
    assert vectors == [[1], [2]]
    assert count == 1
    assert "doc_id=5" in caplog.text
    assert "doc_id=4" not in caplog.text
