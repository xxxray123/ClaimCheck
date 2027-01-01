# ClaimCheck — Engineering Design & Implementation Blueprint (v2.0)

| Field | Value |
| :--- | :--- |
| **Project** | ClaimCheck — Evidence-Grounded Scientific Claim Verification Service |
| **Author** | Raymond (Changrui) Li |
| **Status** | Draft v2.0 — Ready for Implementation |
| **Last Updated** | 2026-12-31 |
| **Core Stack** | Python 3.11+, FastAPI, PostgreSQL 16 (`pgvector`), Redis 7, Pydantic v2, `rank-bm25`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`), Docker |

---

## 1. Executive Summary & Problem Statement

### Background
Verifying scientific claims against research literature poses challenges that standard single-stage RAG pipelines handle poorly:

1. **Lexical vs. semantic mismatch**: Exact biomedical terminology (gene symbols, drug compounds, clinical endpoints) can be missed by dense embeddings, while paraphrased claims are missed by keyword search.
2. **Topical similarity vs. stance**: Two papers on the same topic frequently reach opposite conclusions; bi-encoder similarity alone cannot distinguish supporting from contradicting evidence.
3. **Unverified citations and silent failures**: LLMs can fabricate document or sentence IDs, misalign stances with cited sentences, or fail transiently without clear error boundaries.

### Solution Overview
**ClaimCheck** is a two-stage RAG verification microservice built over the AllenAI SciFact corpus (~5,183 abstracts). Given a scientific claim, it runs **abstract-level hybrid retrieval** (PostgreSQL Full-Text Search + `pgvector` dense search fused via Reciprocal Rank Fusion) and **cross-encoder reranking** to select `top_k` candidate abstracts, performs **per-document sentence selection and stance classification** (`SUPPORT`, `CONTRADICT`, `NOT_ENOUGH_INFO`) aligned 1-to-1 with the official SciFact protocol, enforces a **deterministic server-side citation guardrail**, and aggregates document verdicts to surface **cross-paper evidence conflicts** (`MIXED`).

### Scope: Goals, Non-Goals & Deferred Extensions

| In Scope (V1) | Non-Goals (Out of Scope) | Deferred Stretch Goals (Post-V1) |
| :--- | :--- | :--- |
| Two-stage retrieval (`fts`, `bm25`, `dense`, `hybrid`, `hybrid_rerank`) with configurable `top_k` | Fine-tuning custom LLMs or embedding models | Lightweight single-page web demo for visual evidence highlighting |
| Document-level SciFact-aligned verification + deterministic `MIXED` conflict aggregation | Full-text PDF parsing or OCR table extraction | Independent DeBERTa NLI semantic verification layer (gated on Error Analysis) |
| 0% invalid `(doc_id, sent_idx)` IDs in structured evidence payloads | Multi-node Kubernetes, Kafka, or standalone vector DBs | Offline domain-specific embedding benchmarks (`SPECTER2`, `MedCPT`) |
| Full 300-claim SciFact dev evaluation, automated error attribution, and cost/latency/RPS profiling | Multi-agent orchestration or GraphRAG (unneeded for linear pipeline) | Corpus expansion beyond SciFact |

---

## 2. System Architecture & Request Lifecycle

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion Pipeline"]
        A["SciFact corpus.jsonl"] --> B["Sentence Indexer"]
        B --> C["bge-small-en-v1.5 Encoder (384-d)"]
        C --> D[("PostgreSQL 16 + pgvector")]
    end

    subgraph Online["Online Verification Service (FastAPI)"]
        U["Client / Eval Runner"] --> E["POST /v1/verify"]
        E --> F{"Redis Cache Hit?"}
        F -- "Yes (Update request_id + log)" --> U
        F -- "No" --> G["Stage 1: Hybrid Retrieval (FTS OR-Query + Dense -> RRF)"]
        D --> G
        G --> H["Stage 2: Cross-Encoder Reranker (Top-k)"]
        H --> I["Stage 3: Per-Document LLM Verifier (Pydantic v2)"]
        I --> J["Stage 4: Server-Side ID & Consistency Guardrail"]
        J -- "Invalid Output (Retry <= 1)" --> I
        J -- "Validated" --> K["Stage 5: Conflict Aggregator + Hydrate Text"]
        K --> L["Write Redis + verification_logs"]
        L --> U
    end
```

### 2.1 Offline Ingestion Pipeline
1. **Preserve Ground-Truth Coordinates**: Parse SciFact `corpus.jsonl` (~5,183 abstracts) and store `doc_id`, `title`, concatenated `abstract`, and the original ordered `sentences` array (`JSONB`) so `sent_idx` matches official SciFact sentence annotations without re-tokenization drift.
2. **Batch Embedding & Truncation Policy**: Encode `"{title}. {abstract}"` with `BAAI/bge-small-en-v1.5` (384-d, L2-normalized, max 512 tokens; abstracts exceeding 512 tokens are truncated at the tail and logged during ingestion so truncation rate is known).
3. **Idempotent Upsert**: Upsert into PostgreSQL (`ON CONFLICT (doc_id) DO UPDATE`), populating the generated `tsvector` column and HNSW cosine index. Also record a `corpus_version` hash for cache invalidation.

### 2.2 Online Verification Pipeline
- **Stage 0 — Redis Cache**: Keyed by `SHA-256(normalized_claim, mode, top_k, corpus_version, prompt_version, llm_model)`. Default TTL: 24 hours. On cache hit, the service still assigns a fresh `request_id`, records `cache_hit: true` with actual `total_ms`, and logs the request. Set `bypass_cache: true` for cold-path benchmarks and ablations.
- **Stage 1 — Abstract-Level Retrieval** (`candidate_pool = max(20, top_k * 4)`, branch depth `branch_n = max(30, candidate_pool)`):
  - **PostgreSQL FTS (`fts`)**: Extract normalized non-stopword tokens from the claim and build an **OR-joined `tsquery`** (`term1 | term2 | ...`) ranked by `ts_rank_cd`. *(Avoids `plainto_tsquery`'s default AND-conjunction, which causes zero-recall on long multi-clause scientific claims.)*
  - **True BM25 Baseline (`bm25`)**: In-memory `BM25Okapi` (`rank-bm25`) built over the tokenized SciFact abstracts at startup, providing an authentic BM25 baseline distinct from PostgreSQL Cover Density Ranking.
  - **Dense (`dense`)**: Embed the claim with `bge-small-en-v1.5` and query `pgvector` by cosine distance (`embedding <=> query_vec`).
  - **Hybrid (`hybrid`)**: Fuse `fts` (or `bm25`, configurable) and `dense` ranked lists via **Reciprocal Rank Fusion** ($k = 60$). If a document appears in only one list, its contribution from the absent list is **0**:
    $$\text{RRF}(d) = \sum_{r \in \{\text{lexical}, \text{dense}\}} \mathbb{I}(d \in r) \cdot \frac{1}{k + \text{rank}_r(d)}$$
- **Stage 2 — Cross-Encoder Reranking (`hybrid_rerank`)**: Score `(claim, "{title}. {abstract}")` pairs across the fused candidate pool using `cross-encoder/ms-marco-MiniLM-L6-v2` (512-token cap, preserving the full claim and truncating only the abstract tail) and retain the **Top-`top_k`** abstracts.
- **Stage 3 — Per-Document Sentence Selection & Stance Classification**:
  - Format each retrieved abstract with explicit sentence tags: `[sent_idx] Sentence text`.
  - Invoke a provider-agnostic LLM client (with strict timeout, bounded async concurrency semaphore, and exponential backoff on transient 429/5xx errors) returning a Pydantic v2 schema with **one verdict per retrieved document**: `doc_id`, `label` (`SUPPORT` | `CONTRADICT` | `NOT_ENOUGH_INFO`), `evidence_sent_ids` (list of integers), and `rationale`.
- **Stage 4 — Deterministic Server-Side Guardrail**:
  - **ID & bounds check**: Verify every `doc_id` belongs to the Top-`top_k` candidate set and every `sent_idx` satisfies `0 <= sent_idx < len(sentences)`.
  - **Logical consistency check**: `SUPPORT` or `CONTRADICT` must include at least one valid `sent_idx`; `NOT_ENOUGH_INFO` clears any stray citations.
  - **Bounded recovery & explicit failure separation**: On validation failure, run at most **1 retry** with exact error feedback injected into the prompt. If the retry still fails—or if the LLM times out—do **not** silently disguise the failure as scientific `NOT_ENOUGH_INFO`; mark `guardrail_status = "fallback"` (or top-level `status = "error"` on provider outage) so callers and evaluators can distinguish system failures from genuine insufficient evidence.
  - **Scope of guarantee**: The guardrail guarantees **0% invalid `(doc_id, sent_idx)` IDs in structured `evidences` fields**. Free-text `rationale` strings are advisory explanations and are not guaranteed free of prose errors.
- **Stage 5 — Text Hydration & Evidence Conflict Aggregation**:
  - Hydrate canonical sentence text directly from PostgreSQL (never trusting LLM-quoted text).
  - Deterministically aggregate per-document labels into a claim-level summary:
    - Both `SUPPORT` and `CONTRADICT` present → `claim_verdict = "MIXED"`, `conflict_detected = true`
    - Only `SUPPORT` (and optionally `NOT_ENOUGH_INFO`) → `claim_verdict = "SUPPORT"`
    - Only `CONTRADICT` (and optionally `NOT_ENOUGH_INFO`) → `claim_verdict = "CONTRADICT"`
    - All `NOT_ENOUGH_INFO` → `claim_verdict = "NOT_ENOUGH_INFO"`

---

## 3. Key Architectural Decisions (ADRs)

| ID | Decision | Rationale & Trade-off |
| :--- | :--- | :--- |
| **ADR-1** | **PostgreSQL + `pgvector` as unified store** | Single operational database for FTS, dense vectors, raw sentences, and logs; eliminates dual-write sync bugs. On 5,183 rows, we will benchmark **Exact Cosine Scan vs. HNSW** during M2 to verify whether HNSW latency savings justify any recall trade-off. |
| **ADR-2** | **Distinguish PostgreSQL `fts` from true `bm25`** | PostgreSQL `ts_rank_cd` implements Cover Density Ranking, not BM25. Separating `fts` (with OR-query tokenization) from an explicit `bm25` (`rank-bm25`) baseline keeps IR terminology accurate and ablations trustworthy. |
| **ADR-3** | **Per-document verdicts + deterministic `MIXED` aggregation** | Matches the official SciFact document-level evaluation schema directly (no lossy conversion) while enabling cross-paper conflict detection as a clean, deterministic post-processing step. |
| **ADR-4** | **Abstract-level retrieval → Sentence-level LLM selection** | Preserves surrounding experimental context (population, controls, negation) during retrieval while isolating exact evidence sentences during verification. |
| **ADR-5** | **Separate `POST /v1/retrieve` and `POST /v1/verify` on one codebase** | Allows isolated load testing and retrieval ablations without incurring LLM latency or API costs, while guaranteeing API and evaluation share identical code paths. |

---

## 4. Data Model & PostgreSQL Schema

Save as `app/db/schema.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id      BIGINT PRIMARY KEY,
    title       TEXT NOT NULL,
    abstract    TEXT NOT NULL,
    sentences   JSONB NOT NULL,  -- Ordered raw sentences matching SciFact sent_idx
    tsv         TSVECTOR GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(abstract, '')), 'B')
                ) STORED,
    embedding   VECTOR(384) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_tsv
    ON documents USING GIN (tsv);

CREATE INDEX IF NOT EXISTS idx_documents_embedding_hnsw
    ON documents USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS verification_logs (
    id                UUID PRIMARY KEY,
    claim             TEXT NOT NULL,
    retrieval_mode    TEXT NOT NULL,
    top_k             INT NOT NULL,
    status            TEXT NOT NULL,  -- 'ok' | 'partial_fallback' | 'error'
    claim_verdict     TEXT,           -- 'SUPPORT' | 'CONTRADICT' | 'MIXED' | 'NOT_ENOUGH_INFO' | NULL
    conflict_detected BOOLEAN NOT NULL DEFAULT FALSE,
    document_verdicts JSONB NOT NULL,
    guardrail_status  TEXT NOT NULL,  -- 'passed' | 'retried_passed' | 'fallback' | 'error'
    cache_hit         BOOLEAN NOT NULL DEFAULT FALSE,
    token_usage       JSONB,          -- {input_tokens, output_tokens, estimated_cost_usd}
    latency_ms        JSONB NOT NULL, -- {retrieval_ms, rerank_ms, llm_ms, total_ms}
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_verification_logs_created_at
    ON verification_logs (created_at DESC);
```

---

## 5. API Contracts (FastAPI + Pydantic v2)

### 5.1 `POST /v1/verify`

**Request**
```json
{
  "claim": "Vitamin D supplementation reduces the risk of acute respiratory tract infection.",
  "mode": "hybrid_rerank",
  "top_k": 5,
  "bypass_cache": false
}
```
- `mode`: `"fts" | "bm25" | "dense" | "hybrid" | "hybrid_rerank"` (default determined empirically in M2).
- `top_k`: integer `1..10` (default `5`).

**Response (`200 OK`)**
```json
{
  "request_id": "9f2b1c40-8a11-4d2e-9b71-0e8f5b2a11c3",
  "status": "ok",
  "claim": "Vitamin D supplementation reduces the risk of acute respiratory tract infection.",
  "claim_verdict": "SUPPORT",
  "conflict_summary": {
    "conflict_detected": false,
    "support_count": 1,
    "contradict_count": 0,
    "not_enough_info_count": 4
  },
  "document_verdicts": [
    {
      "doc_id": 14717500,
      "title": "Vitamin D supplementation to prevent acute respiratory tract infections",
      "label": "SUPPORT",
      "rerank_score": 0.942,
      "rationale": "Sentence 4 reports a statistically significant reduction in acute respiratory tract infection risk across all participants.",
      "evidences": [
        {
          "sent_idx": 4,
          "text": "Vitamin D supplementation reduced the risk of acute respiratory tract infection among all participants."
        }
      ]
    }
  ],
  "metadata": {
    "retrieval_mode": "hybrid_rerank",
    "top_k": 5,
    "guardrail_status": "passed",
    "cache_hit": false,
    "token_usage": {
      "input_tokens": 1180,
      "output_tokens": 145,
      "estimated_cost_usd": 0.00026
    },
    "latency_ms": {
      "retrieval_ms": 18.4,
      "rerank_ms": 92.1,
      "llm_ms": 640.5,
      "total_ms": 754.2
    }
  }
}
```

### 5.2 Supporting Endpoints
- `POST /v1/retrieve`: Accepts `{claim, mode, top_k}` and returns ranked candidate abstracts with scores and `retrieval_ms`/`rerank_ms` (no LLM call; used for retrieval ablations and load tests).
- `GET /v1/documents/{doc_id}`: Returns `{doc_id, title, sentences: [{sent_idx, text}]}` (`404` if not found).
- `GET /v1/health`: Returns `200 OK` with `{status, postgres, pgvector, redis, models_loaded, corpus_count}` (`503` if any required dependency is down).

---

## 6. Evaluation, Error Analysis & Benchmarking

All evaluations run via `eval/run_eval.py` against the public **AllenAI SciFact** dataset (`corpus.jsonl` + `claims_dev.jsonl`, 300 dev claims).
- **Split discipline**: Use a fixed-seed stratified **90-claim dev subset** strictly for prompt/hyperparameter iteration, and run the **full 300-claim dev set** for all final reported numbers (explicitly documenting which subset was tuned vs. evaluated).

### 6.1 Three-Tier Quality Metrics
To avoid conflating ID formatting with factual accuracy, report three distinct metric tiers aligned with SciFact's official document-level evaluator:

1. **Citation Validity (Guardrail Tier)**: `%` of structured `(doc_id, sent_idx)` citations that exist in the retrieved candidate set — measured **before** vs. **after** Stage 4 (target post-guardrail = **100% valid / 0% fabricated IDs**).
2. **Evidence Correctness (SciFact Sentence-Level)**: Official SciFact **Sentence Selection F1** (evaluating multi-sentence evidence sets per document) and **Abstract-Level Label+Evidence F1** (`Abstract-Rationale` and `Abstract-Label-Only` F1).
3. **Stance Correctness & Conflict Quality**: Document-level `SUPPORT` / `CONTRADICT` / `NOT_ENOUGH_INFO` precision/recall/F1, plus manual spot-check precision on `MIXED` conflict detections.

### 6.2 Experiment Matrix

| Experiment | Configuration | Primary Metrics |
| :--- | :--- | :--- |
| **1. PostgreSQL FTS** | `mode="fts"` (OR-query `ts_rank_cd`) | Abstract Recall@5, MRR@5, Hit@5 |
| **2. True BM25 Baseline** | `mode="bm25"` (`BM25Okapi`) | Abstract Recall@5, MRR@5, Hit@5 |
| **3. Dense Baseline** | `mode="dense"` (`bge-small-en-v1.5`; compare Exact vs. HNSW) | Abstract Recall@5, MRR@5, Hit@5 + Index Latency |
| **4. Hybrid Fusion** | `mode="hybrid"` (Lexical + Dense via RRF) | Abstract Recall@5, MRR@5, Hit@5 |
| **5. Two-Stage Full Pipeline** | `mode="hybrid_rerank"` (RRF → Cross-Encoder) | Recall@5, MRR@5 + Full SciFact Abstract/Sentence F1 |
| **6. Gold-Abstract Upper Bound** | Feed ground-truth abstracts directly to Stage 3–4 | Upper-bound Sentence F1 & Stance F1 |

### 6.3 Automated Error Attribution
For every incorrect dev prediction, `eval/run_eval.py` automatically assigns a mutually exclusive root-cause bucket:
- **Retrieval Failure**: Gold document absent from Stage 1 candidate pool.
- **Reranking Failure**: Gold document present in Stage 1 pool but dropped by Stage 2 Cross-Encoder.
- **Evidence Selection Failure**: Gold document reached Stage 3, stance correct or attempted, but required evidence sentence set missed.
- **Stance Classification Failure**: Correct evidence sentences selected, but predicted label (`SUPPORT` vs. `CONTRADICT` vs. `NEI`) wrong.
- **Guardrail Failure**: Valid LLM answer wrongly rejected or malformed output forced into fallback.
- **System Failure**: Timeout, rate limit, or unhandled provider error.

### 6.4 Cost–Latency–Quality & Load Benchmarking
- Record **hardware specs** (CPU/RAM/Docker limits) and **concurrency level** alongside every benchmark.
- Measure **P50 / P95 / P99 server processing latency** per stage (`retrieval_ms`, `rerank_ms`, `llm_ms`, `cache_hit_ms`) and **steady-state RPS** on both `POST /v1/retrieve` and cached `POST /v1/verify`.
- Compare **Fast** (`dense` + LLM) vs. **Balanced** (`hybrid_rerank` + LLM) on **Recall@5, Abstract F1, P95 Latency, and USD per 1,000 claims**.

---

## 7. Operational Readiness

- **Model Lifecycle & Concurrency**: Load `bge-small-en-v1.5`, `ms-marco-MiniLM-L6-v2`, and the `BM25Okapi` index once during FastAPI `lifespan` startup. Execute CPU model inference inside a bounded `ThreadPoolExecutor` so synchronous PyTorch calls do not block the `asyncio` event loop.
- **LLM Resilience**: Enforce per-call timeout (`LLM_TIMEOUT_SEC=15`), bounded concurrency (`asyncio.Semaphore`), and exponential backoff on HTTP 429/5xx.
- **Configuration**: Manage all runtime settings (`DATABASE_URL`, `REDIS_URL`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `CORPUS_VERSION`, `PROMPT_VERSION`, `RRF_K=60`, `MAX_GUARDRAIL_RETRIES=1`) via `pydantic-settings` and `.env.example`.
- **Testing (`pytest`)**:
  - Unit tests: OR-query FTS builder, RRF single-list and dual-list math, SciFact evaluator scoring, conflict aggregation (`MIXED`), and all guardrail edge cases (bad `doc_id`, out-of-range `sent_idx`, empty evidence on `SUPPORT`, retry-then-pass, retry-then-fallback, provider timeout → `status="error"`).
  - Integration tests: Containerized Postgres + Redis verifying ingestion idempotency, retrieval modes, cache hit telemetry, and `/v1/health`.

---

## 8. Repository Layout & Phased Milestones

### Directory Structure
```text
claimcheck/
├── docker-compose.yml            # pgvector/pgvector:pg16, redis:7-alpine, api
├── Dockerfile
├── pyproject.toml
├── .env.example
├── IMPLEMENTATION_BLUEPRINT.md
├── app/
│   ├── main.py                   # FastAPI app + lifespan model/BM25 preloading
│   ├── config.py                 # Pydantic Settings
│   ├── schemas.py                # Pydantic v2 API & per-document LLM contracts
│   ├── db/
│   │   ├── schema.sql
│   │   └── repository.py         # Async psycopg queries (FTS OR-query, Dense, Logs)
│   ├── retrieval/
│   │   ├── embedder.py           # bge-small-en-v1.5 wrapper (truncation logging)
│   │   ├── bm25.py               # In-memory BM25Okapi baseline
│   │   ├── fusion.py             # RRF fusion logic
│   │   ├── reranker.py           # ms-marco-MiniLM-L6-v2 wrapper
│   │   └── service.py            # Unified 5-mode retrieval orchestrator
│   ├── verification/
│   │   ├── llm_client.py         # Provider-agnostic client + timeout/retry/token tracking
│   │   ├── guardrail.py          # Deterministic ID & consistency validator
│   │   ├── aggregator.py         # Document-level -> claim-level conflict aggregator
│   │   └── service.py            # End-to-end verify orchestrator
│   └── cache/
│       └── redis_cache.py        # Versioned SHA-256 async Redis cache
├── scripts/
│   └── ingest_scifact.py         # Download SciFact corpus, embed, upsert to Postgres
├── eval/
│   ├── scifact_metrics.py        # Official SciFact document & sentence F1 scorer
│   ├── error_analysis.py         # Automated 6-bucket root-cause classifier
│   ├── run_eval.py               # 5-way retrieval ablation + Gold upper bound + cost table
│   └── load_test.py              # Cold/hot P50/P95/P99 latency & RPS benchmark
└── tests/
    ├── test_fusion.py
    ├── test_guardrail.py
    ├── test_aggregator.py
    └── test_api.py
```

### Delivery Milestones

| Milestone | Scope | Definition of Done (DoD) |
| :--- | :--- | :--- |
| **M1: Foundation & Ingestion** | Docker Compose (`pgvector` + `redis`), `schema.sql`, `config.py`, `ingest_scifact.py` | Containers boot cleanly; all ~5,183 SciFact abstracts indexed in Postgres with verified `tsvector`, 384-d embeddings, and logged truncation statistics. |
| **M2: Retrieval, Reranking & Ablation** | `embedder.py`, `bm25.py`, `repository.py`, `fusion.py`, `reranker.py`, `POST /v1/retrieve` | All 5 modes (`fts`, `bm25`, `dense`, `hybrid`, `hybrid_rerank`) and Exact-vs-HNSW benchmark run reproducibly on SciFact dev; empirical metrics table generated and default retrieval mode selected based on observed accuracy/latency trade-offs. |
| **M3: Verification, Guardrail & API** | `llm_client.py`, `guardrail.py`, `aggregator.py`, `redis_cache.py`, `POST /v1/verify`, `pytest` | Per-document verification and `MIXED` conflict aggregation pass end-to-end; all guardrail/timeout unit tests pass with 0% invalid structured citation IDs; versioned Redis cache verified. |
| **M4: Full Eval, Error Analysis & Benchmarks** | Full 300-claim SciFact eval, Gold upper bound, automated error attribution, cost/P99/RPS load tests, `README.md` | Complete reproducible evaluation report, 6-bucket error breakdown, and cost–latency–quality table published in `README.md`. |
