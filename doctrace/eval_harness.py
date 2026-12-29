from collections.abc import Sequence
import re
import time

import numpy as np

from doctrace.indexer import tokenize
from doctrace.models import (
    CaseEvalResult,
    CitationClaim,
    CitationFaithfulnessResult,
    EvalCase,
    EvalSummary,
    LatencyStats,
    ModeEvalReport,
    RetrievalMode,
    SearchHit,
)
from doctrace.retriever import HybridRetriever

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)
_CITE_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _content_tokens(text: str) -> list[str]:
    raw = tokenize(text)
    filtered = [t for t in raw if t not in _STOPWORDS]
    return filtered if filtered else raw


def _parse_answer_claims(answer_text: str) -> list[CitationClaim]:
    claims: list[CitationClaim] = []
    for segment in _CLAIM_SPLIT_RE.split(answer_text.strip()):
        seg = segment.strip()
        if not seg:
            continue
        cited = [c.strip() for c in _CITE_TAG_RE.findall(seg) if c.strip()]
        cleaned_claim = _CITE_TAG_RE.sub("", seg).strip(" .,;:")
        if cleaned_claim or cited:
            claims.append(CitationClaim(claim=cleaned_claim, cited_ids=cited))
    return claims


def _resolve_cited_hit(raw_ref: str, hits: Sequence[SearchHit]) -> SearchHit | None:
    ref = raw_ref.strip().strip("[]").strip()
    if not ref:
        return None
    if ":" in ref:
        doc_part, chunk_part = ref.split(":", 1)
        for hit in hits:
            if hit.doc_id == doc_part and hit.chunk_id == chunk_part:
                return hit
        return None
    for hit in hits:
        if hit.chunk_id == ref or hit.doc_id == ref:
            return hit
    return None


def _is_claim_grounded(
    claim_text: str,
    chunk_text: str,
    support_threshold: float = 0.5,
) -> bool:
    claim_tokens = _content_tokens(claim_text)
    if not claim_tokens:
        return False

    chunk_tokens = set(tokenize(chunk_text))
    if not chunk_tokens:
        return False

    # Require exact match on numeric/code tokens so fabricated numbers cannot pass via prose overlap.
    numeric_tokens = [t for t in claim_tokens if any(ch.isdigit() for ch in t)]
    if any(num_tok not in chunk_tokens for num_tok in numeric_tokens):
        return False

    chunk_prefixes = {t[:5] for t in chunk_tokens if len(t) >= 5}
    matched = 0
    for tok in claim_tokens:
        if tok in chunk_tokens or (len(tok) >= 5 and tok[:5] in chunk_prefixes):
            matched += 1

    return (matched / len(claim_tokens)) >= support_threshold


def evaluate_citation_faithfulness(
    hits: Sequence[SearchHit],
    claims: Sequence[CitationClaim] | None = None,
    answer_text: str | None = None,
    support_threshold: float = 0.5,
) -> CitationFaithfulnessResult:
    active_claims: list[CitationClaim] = []
    if claims is not None:
        if not claims:
            return CitationFaithfulnessResult(
                score=0.0,
                total_claims=0,
                supported_claims=0,
                valid_citations=0,
                hallucinated_citations=0,
                unsupported_citations=0,
            )
        active_claims = list(claims)
    elif answer_text is not None:
        if not answer_text.strip():
            return CitationFaithfulnessResult(
                score=0.0,
                total_claims=0,
                supported_claims=0,
                valid_citations=0,
                hallucinated_citations=0,
                unsupported_citations=0,
            )
        active_claims = _parse_answer_claims(answer_text)
    elif hits:
        top = hits[0]
        active_claims = [
            CitationClaim(claim=top.citation.quote, cited_ids=[top.citation.ref])
        ]
    else:
        return CitationFaithfulnessResult(
            score=1.0,
            total_claims=0,
            supported_claims=0,
            valid_citations=0,
            hallucinated_citations=0,
            unsupported_citations=0,
        )

    if not active_claims:
        return CitationFaithfulnessResult(
            score=0.0,
            total_claims=0,
            supported_claims=0,
            valid_citations=0,
            hallucinated_citations=0,
            unsupported_citations=0,
        )

    valid_citations = 0
    hallucinated_citations = 0
    unsupported_citations = 0
    supported_claims = 0
    total_checks = 0

    for item in active_claims:
        if not item.cited_ids:
            total_checks += 1
            unsupported_citations += 1
            continue

        claim_valid = 0
        claim_bad = 0
        for raw_id in item.cited_ids:
            total_checks += 1
            matched_hit = _resolve_cited_hit(raw_id, hits)
            if matched_hit is None:
                hallucinated_citations += 1
                claim_bad += 1
            elif _is_claim_grounded(
                item.claim, matched_hit.text, support_threshold=support_threshold
            ):
                valid_citations += 1
                claim_valid += 1
            else:
                unsupported_citations += 1
                claim_bad += 1

        if claim_valid > 0 and claim_bad == 0:
            supported_claims += 1

    score = valid_citations / total_checks if total_checks > 0 else 0.0
    return CitationFaithfulnessResult(
        score=score,
        total_claims=len(active_claims),
        supported_claims=supported_claims,
        valid_citations=valid_citations,
        hallucinated_citations=hallucinated_citations,
        unsupported_citations=unsupported_citations,
    )


def _compute_recall(hits: Sequence[SearchHit], relevant_ids: Sequence[str]) -> float:
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    matched = sum(
        1
        for rel in rel_set
        if any(h.chunk_id == rel or h.doc_id == rel for h in hits)
    )
    return matched / len(rel_set)


def _compute_rr(hits: Sequence[SearchHit], relevant_ids: Sequence[str]) -> float:
    rel_set = set(relevant_ids)
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk_id in rel_set or hit.doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def evaluate_mode(
    retriever: HybridRetriever,
    cases: Sequence[EvalCase],
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rrf_k: int = 60,
    support_threshold: float = 0.5,
) -> ModeEvalReport:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    if not cases:
        return ModeEvalReport(
            mode=mode,
            num_cases=0,
            k=top_k,
            recall_at_5=0.0,
            recall_at_k=0.0,
            mrr=0.0,
            citation_faithfulness=0.0,
            hallucinated_citations=0,
            latency=LatencyStats(mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, max_ms=0.0),
            cases=[],
        )

    fetch_k = max(top_k, 5)
    case_results: list[CaseEvalResult] = []
    latencies: list[float] = []
    total_hallucinated = 0

    for case in cases:
        t0 = time.perf_counter_ns()
        response = retriever.search(
            query=case.query,
            mode=mode,
            top_k=fetch_k,
            rrf_k=rrf_k,
        )
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        latencies.append(wall_ms)

        hits_at_5 = response.hits[:5]
        hits_at_k = response.hits[:top_k]

        r_at_5 = _compute_recall(hits_at_5, case.relevant_ids)
        r_at_k = _compute_recall(hits_at_k, case.relevant_ids)
        rr = _compute_rr(hits_at_k, case.relevant_ids)
        faith = evaluate_citation_faithfulness(
            hits=hits_at_k,
            claims=case.claims or None,
            answer_text=case.answer_text,
            support_threshold=support_threshold,
        )
        total_hallucinated += faith.hallucinated_citations

        case_results.append(
            CaseEvalResult(
                case_id=case.case_id,
                recall_at_5=r_at_5,
                recall_at_k=r_at_k,
                reciprocal_rank=rr,
                citation_faithfulness=faith.score,
                hallucinated_citations=faith.hallucinated_citations,
                latency_ms=wall_ms,
            )
        )

    lat_arr = np.array(latencies, dtype=np.float64)
    n = len(case_results)
    return ModeEvalReport(
        mode=mode,
        num_cases=n,
        k=top_k,
        recall_at_5=sum(c.recall_at_5 for c in case_results) / n,
        recall_at_k=sum(c.recall_at_k for c in case_results) / n,
        mrr=sum(c.reciprocal_rank for c in case_results) / n,
        citation_faithfulness=sum(c.citation_faithfulness for c in case_results) / n,
        hallucinated_citations=total_hallucinated,
        latency=LatencyStats(
            mean_ms=float(np.mean(lat_arr)),
            p50_ms=float(np.percentile(lat_arr, 50)),
            p95_ms=float(np.percentile(lat_arr, 95)),
            max_ms=float(np.max(lat_arr)),
        ),
        cases=case_results,
    )


def run_eval_suite(
    retriever: HybridRetriever,
    cases: Sequence[EvalCase],
    modes: Sequence[RetrievalMode] = ("bm25", "dense", "hybrid"),
    top_k: int = 5,
    rrf_k: int = 60,
    support_threshold: float = 0.5,
) -> EvalSummary:
    reports: dict[RetrievalMode, ModeEvalReport] = {}
    for mode in modes:
        reports[mode] = evaluate_mode(
            retriever=retriever,
            cases=cases,
            mode=mode,
            top_k=top_k,
            rrf_k=rrf_k,
            support_threshold=support_threshold,
        )
    return EvalSummary(reports=reports)
