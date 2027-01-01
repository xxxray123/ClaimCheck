CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS corpus_state (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    corpus_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    max_tokens INT NOT NULL,
    truncated_count INT NOT NULL
);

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
