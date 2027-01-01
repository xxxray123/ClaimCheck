from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StringConstraints

from app.config import Mode


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=8192, pattern=r"^[^\x00]+$"
        ),
    ]
    mode: Mode | None = None
    top_k: int = Field(5, ge=1, le=10, strict=True)


class Sentence(BaseModel):
    sent_idx: int
    text: str


class Document(BaseModel):
    doc_id: int
    title: str
    sentences: list[Sentence]


class Candidate(BaseModel):
    doc_id: int
    title: str
    abstract: str
    score: float
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    _pool_ids: list[int] = PrivateAttr(default_factory=list)
    mode: Mode
    candidates: list[Candidate]
    retrieval_ms: float
    rerank_ms: float


Label = Literal["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]


class VerificationRequest(RetrievalRequest):
    bypass_cache: bool = Field(False, strict=True)


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    doc_id: int
    label: Label
    evidence_sent_ids: list[int]
    rationale: str = Field(min_length=1, max_length=4096, pattern=r"^[^\x00]+$")


class DocumentVerdict(BaseModel):
    doc_id: int
    title: str
    label: Label | None
    rerank_score: float | None = None
    rationale: str
    evidences: list[Sentence]
    failure: Literal["guardrail", "system"] | None = None


class ConflictSummary(BaseModel):
    conflict_detected: bool
    support_count: int
    contradict_count: int
    not_enough_info_count: int


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class Latency(BaseModel):
    retrieval_ms: float = 0
    rerank_ms: float = 0
    llm_ms: float = 0
    total_ms: float = 0


class Metadata(BaseModel):
    llm_provider: str
    llm_model: str
    retrieval_mode: Mode
    top_k: int
    guardrail_status: Literal["passed", "retried_passed", "fallback", "error"]
    cache_hit: bool = False
    token_usage: TokenUsage
    latency_ms: Latency
    raw_citations: int = 0
    valid_raw_citations: int = 0


class VerificationResult(BaseModel):
    _pool_ids: list[int] = PrivateAttr(default_factory=list)
    request_id: UUID
    status: Literal["ok", "partial_fallback", "error"]
    claim: str
    claim_verdict: Label | Literal["MIXED"] | None
    conflict_summary: ConflictSummary
    document_verdicts: list[DocumentVerdict]
    metadata: Metadata
