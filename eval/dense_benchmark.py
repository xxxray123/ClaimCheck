"""Compare cosine scan plans on precomputed query embeddings."""

import asyncio
import json
from pathlib import Path
from statistics import mean

from psycopg_pool import AsyncConnectionPool

from app.config import Settings
from app.db.repository import DENSE
from app.retrieval.embedder import Embedder
from eval.load_test import distribution, hardware
from eval.run_eval import metrics


async def measure(conn, vector, exact):
    value = json.dumps(vector, allow_nan=False)
    async with conn.transaction():
        if exact:
            await conn.execute("SET LOCAL enable_indexscan = off")
        else:
            await conn.execute("SET LOCAL enable_seqscan = off")
            await conn.execute("SET LOCAL hnsw.ef_search = 80")
        row = await (
            await conn.execute(
                "EXPLAIN (ANALYZE, FORMAT JSON) " + DENSE, (value, value, 5)
            )
        ).fetchone()
        plan = row[0][0]
        nodes = [plan["Plan"]]
        found = False
        while nodes:
            node = nodes.pop()
            nodes.extend(node.get("Plans", []))
            if exact and node["Node Type"] == "Seq Scan":
                found = True
            if not exact and "hnsw" in node.get("Index Name", ""):
                found = True
        if not found:
            raise RuntimeError(
                "Unexpected query plan: " + str(plan["Plan"]["Node Type"])
            )
        ids = [
            doc_id
            for doc_id, _ in await (
                await conn.execute(DENSE, (value, value, 5))
            ).fetchall()
        ]
        return ids, plan["Execution Time"]


async def main():
    cfg = Settings()
    rows = [
        json.loads(s)
        for s in (cfg.data_dir / "claims_dev.jsonl").read_text().splitlines()
    ]
    if len(rows) != 300:
        raise ValueError("Expected all 300 dev claims")
    model = Embedder(cfg)
    vectors = model.encode([row["claim"] for row in rows])
    timings = {True: [], False: []}
    scores = {True: [], False: []}
    overlap = []
    async with AsyncConnectionPool(cfg.database_url) as pool, pool.connection() as conn:
        for i, (claim, vec) in enumerate(zip(rows, vectors, strict=True)):
            hits = {}
            for exact in [bool(i % 2), not bool(i % 2)]:
                ids, elapsed = await measure(conn, vec, exact)
                timings[exact].append(elapsed)
                hits[exact] = set(ids)
                gold = set(claim["cited_doc_ids"])
                if gold:
                    scores[exact].append(metrics(ids, gold)[0])
            overlap.append(len(hits[True] & hits[False]) / 5)
    results = {
        "claims": len(rows),
        "concurrency": 1,
        "hardware": hardware(),
        "ann_overlap@5": mean(overlap),
    }
    for exact, label in [(True, "exact"), (False, "hnsw")]:
        results[label] = {
            "recall@5": mean(scores[exact]),
            **distribution(timings[exact]),
        }
    output = Path("eval/results/dense-index.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    asyncio.run(main())
