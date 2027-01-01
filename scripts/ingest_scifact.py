import argparse
import hashlib
import json
import logging
import tarfile
import tempfile
from pathlib import Path
from shutil import copyfileobj

import httpx
import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.retrieval.embedder import Embedder

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCHEMA = Path(__file__).resolve().parents[1] / "app/db/schema.sql"
logger = logging.getLogger(__name__)


class Paper(BaseModel):
    model_config = ConfigDict(strict=True)
    doc_id: int = Field(gt=0, le=2**63 - 1)
    title: str
    abstract: list[str] = Field(min_length=1)

    @property
    def text(self):
        return " ".join(self.abstract)


def download(directory: Path):
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        archive = Path(temp) / "data.tar.gz"
        with httpx.stream("GET", URL, follow_redirects=True, timeout=90) as response:
            response.raise_for_status()
            with archive.open("wb") as out:
                for chunk in response.iter_bytes():
                    out.write(chunk)
        with tarfile.open(archive) as tar:
            for name in ("corpus.jsonl", "claims_dev.jsonl"):
                source = tar.getmember("data/" + name)
                if not source.isfile():
                    raise ValueError(f"Invalid archive member: {name}")
                with (
                    tar.extractfile(source) as reader,
                    (Path(temp) / name).open("wb") as out,
                ):
                    copyfileobj(reader, out)
        for name in ("corpus.jsonl", "claims_dev.jsonl"):
            if not (directory / name).exists():
                (Path(temp) / name).replace(directory / name)


def read_corpus(path: Path):
    papers = {}
    with path.open(encoding="utf-8") as data:
        for line_no, line in enumerate(data, 1):
            paper = Paper.model_validate_json(line)
            if paper.doc_id in papers:
                raise ValueError(f"Duplicate doc_id {paper.doc_id} on line {line_no}")
            papers[paper.doc_id] = paper
    if not papers:
        raise ValueError("Empty corpus")
    return [papers[key] for key in sorted(papers)]


def audit_coordinates(papers: list[Paper], path: Path):
    by_id = {paper.doc_id: paper for paper in papers}
    claims = set()
    citations = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["id"] in claims:
                raise ValueError(f"Duplicate claim {row['id']}")
            claims.add(row["id"])
            for doc_id in row["cited_doc_ids"]:
                if doc_id not in by_id:
                    raise ValueError(f"Unknown cited document {doc_id}")
            for key, evidence in row["evidence"].items():
                paper = by_id[int(key)]
                for item in evidence:
                    for idx in item["sentences"]:
                        if type(idx) is not int or not 0 <= idx < len(paper.abstract):
                            raise ValueError(
                                f"Invalid citation: claim={row['id']} doc_id={key} sent_idx={idx}"
                            )
                        citations += 1
    if not claims:
        raise ValueError("Empty dev set")
    logger.info(
        "Validated %d claims and %d evidence references", len(claims), citations
    )
    return len(claims), citations


def ingest(conn, papers, embedder, settings, batch_size):
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [
                settings.corpus_version,
                settings.embedding_model,
                settings.embedding_max_tokens,
            ]
        ).encode()
    )
    truncated = 0
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(SCHEMA.read_text())
        cur.execute("""
            CREATE TEMP TABLE staged ON COMMIT DROP AS
            SELECT doc_id,title,abstract,sentences,embedding FROM documents WITH NO DATA
        """)
        with cur.copy(
            "COPY staged (doc_id,title,abstract,sentences,embedding) FROM STDIN"
        ) as copy:
            for start in range(0, len(papers), batch_size):
                batch = papers[start : start + batch_size]
                vectors, count = embedder.encode_documents(
                    [p.doc_id for p in batch], [f"{p.title}. {p.text}" for p in batch]
                )
                truncated += count
                for paper, vector in zip(batch, vectors, strict=True):
                    digest.update(paper.model_dump_json().encode())
                    copy.write_row(
                        (
                            paper.doc_id,
                            paper.title,
                            paper.text,
                            Jsonb(paper.abstract),
                            json.dumps(vector, allow_nan=False),
                        )
                    )
                logger.info("Embedded %d/%d", start + len(batch), len(papers))
        cur.execute("LOCK TABLE documents IN SHARE ROW EXCLUSIVE MODE")
        cur.execute("""
            INSERT INTO documents (doc_id, title, abstract, sentences, embedding)
            SELECT doc_id, title, abstract, sentences, embedding FROM staged
            ON CONFLICT (doc_id) DO UPDATE SET
                title = excluded.title, abstract = excluded.abstract,
                sentences = excluded.sentences, embedding = excluded.embedding
        """)
        cur.execute("""
            SELECT count(*), count(*) FILTER (WHERE
              length(tsv) > 0 AND vector_dims(embedding) = 384
              AND abs(vector_norm(embedding) - 1) < 0.0001
              AND jsonb_array_length(sentences) > 0)
            FROM documents
        """)
        total, valid = cur.fetchone()
        if total != len(papers) or valid != total:
            raise ValueError(
                f"Index validation failed: expected {len(papers)}, found {total}, valid {valid}"
            )
        version = digest.hexdigest()
        cur.execute(
            """
            INSERT INTO corpus_state (corpus_version, embedding_model, max_tokens, truncated_count)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (singleton) DO UPDATE SET
                corpus_version = excluded.corpus_version, embedding_model = excluded.embedding_model,
                max_tokens = excluded.max_tokens, truncated_count = excluded.truncated_count
        """,
            (
                version,
                settings.embedding_model,
                settings.embedding_max_tokens,
                truncated,
            ),
        )
        cur.execute("ANALYZE documents")
    logger.info(
        "Validated %d documents, truncated %d (%.2f%%), corpus_version=%s",
        total,
        truncated,
        100 * truncated / total,
        version,
    )
    return version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate corpus and dev evidence coordinates without loading models",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    settings = Settings()
    logging.basicConfig(level=settings.log_level)
    if args.download or args.download_only:
        download(settings.data_dir)
    papers = read_corpus(settings.data_dir / "corpus.jsonl")
    logger.info("Read %d documents", len(papers))
    if args.download_only or args.audit_only:
        audit_coordinates(papers, settings.data_dir / "claims_dev.jsonl")
        return
    embedder = Embedder(settings)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        ingest(conn, papers, embedder, settings, args.batch_size)


if __name__ == "__main__":
    main()
