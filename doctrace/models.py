from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RetrievalMode = Literal["bm25", "dense", "hybrid"]


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    text: str
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str
    doc_id: str
    chunk_id: str
    quote: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class TimingBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bm25_ms: float = Field(ge=0.0)
    dense_ms: float = Field(ge=0.0)
    fusion_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    text: str
    citation: Citation
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    dense_weight: float = Field(default=1.0, ge=0.0)

    @model_validator(mode="after")
    def _check_weights(self) -> "SearchRequest":
        if self.mode == "hybrid" and (self.bm25_weight + self.dense_weight) <= 0.0:
            raise ValueError("bm25_weight + dense_weight must be positive in hybrid mode")
        return self


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    mode: RetrievalMode
    hits: list[SearchHit]
    timing: TimingBreakdown


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[Document]
    chunk_size: int = Field(default=400, ge=32, le=8192)
    chunk_overlap: int = Field(default=64, ge=0)
    reset: bool = False

    @model_validator(mode="after")
    def _check_chunk_bounds(self) -> "IndexRequest":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class IndexResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    indexed_documents: int = Field(ge=0)
    indexed_chunks: int = Field(ge=0)


class CitationClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    cited_ids: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    query: str
    relevant_ids: list[str] = Field(min_length=1)
    answer_text: str | None = None
    claims: list[CitationClaim] = Field(default_factory=list)


class CitationFaithfulnessResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    total_claims: int = Field(ge=0)
    supported_claims: int = Field(ge=0)
    valid_citations: int = Field(ge=0)
    hallucinated_citations: int = Field(ge=0)
    unsupported_citations: int = Field(ge=0)


class LatencyStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_ms: float = Field(ge=0.0)
    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)
    max_ms: float = Field(ge=0.0)


class CaseEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    recall_at_5: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    citation_faithfulness: float = Field(ge=0.0, le=1.0)
    hallucinated_citations: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)


class ModeEvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode
    num_cases: int = Field(ge=0)
    k: int = Field(ge=1)
    recall_at_5: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    citation_faithfulness: float = Field(ge=0.0, le=1.0)
    hallucinated_citations: int = Field(ge=0)
    latency: LatencyStats
    cases: list[CaseEvalResult] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[EvalCase] = Field(min_length=1)
    modes: list[RetrievalMode] = Field(
        default_factory=lambda: ["bm25", "dense", "hybrid"]
    )
    top_k: int = Field(default=5, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)


class EvalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reports: dict[RetrievalMode, ModeEvalReport]
