from collections.abc import Sequence
import re
import time

from doctrace.indexer import CorpusIndex, tokenize
from doctrace.models import (
    Chunk,
    Citation,
    RetrievalMode,
    SearchHit,
    SearchResponse,
    TimingBreakdown,
)

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("RRF constant k must be >= 1")
    if not ranked_lists:
        return []

    list_weights = (
        [1.0] * len(ranked_lists) if weights is None else [float(w) for w in weights]
    )
    if len(list_weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")
    if any(w < 0.0 for w in list_weights):
        raise ValueError("RRF weights must be non-negative")

    fused_scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    seen_counter = 0

    for weight, items in zip(list_weights, ranked_lists, strict=True):
        if weight == 0.0:
            continue
        seen_in_list: set[str] = set()
        rank_pos = 0
        for item_id in items:
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            rank_pos += 1
            fused_scores[item_id] = fused_scores.get(item_id, 0.0) + (
                weight / (k + rank_pos)
            )
            if item_id not in best_rank or rank_pos < best_rank[item_id]:
                best_rank[item_id] = rank_pos
            if item_id not in first_seen:
                first_seen[item_id] = seen_counter
                seen_counter += 1

    ordered = sorted(
        fused_scores.items(),
        key=lambda pair: (-pair[1], best_rank[pair[0]], first_seen[pair[0]], pair[0]),
    )
    return ordered


def _extract_citation(chunk: Chunk, query: str) -> Citation:
    q_tokens = set(tokenize(query))
    q_prefixes = {t[:4] for t in q_tokens if len(t) >= 4}

    best_span = (0, len(chunk.text))
    best_score = -1.0

    for match in _SENTENCE_RE.finditer(chunk.text):
        s_start, s_end = match.span()
        while s_start < s_end and chunk.text[s_start].isspace():
            s_start += 1
        while s_end > s_start and chunk.text[s_end - 1].isspace():
            s_end -= 1
        if s_end <= s_start:
            continue

        span_tokens = set(tokenize(chunk.text[s_start:s_end]))
        exact = len(q_tokens & span_tokens)
        prefix = sum(
            1 for tok in span_tokens if len(tok) >= 4 and tok[:4] in q_prefixes
        )
        score = exact * 2.0 + prefix * 0.5
        if score > best_score:
            best_score = score
            best_span = (s_start, s_end)

    local_start, local_end = best_span
    return Citation(
        ref=f"[{chunk.doc_id}:{chunk.chunk_id}]",
        doc_id=chunk.doc_id,
        chunk_id=chunk.chunk_id,
        quote=chunk.text[local_start:local_end],
        start_char=chunk.start_char + local_start,
        end_char=chunk.start_char + local_end,
    )


class HybridRetriever:
    def __init__(self, index: CorpusIndex) -> None:
        self.index = index

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> SearchResponse:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if bm25_weight < 0.0 or dense_weight < 0.0:
            raise ValueError("weights must be non-negative")
        if mode == "hybrid" and (bm25_weight + dense_weight) <= 0.0:
            raise ValueError("bm25_weight + dense_weight must be positive in hybrid mode")

        t_start = time.perf_counter_ns()
        chunks = self.index.chunks
        if not chunks or not query.strip():
            elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
            return SearchResponse(
                query=query,
                mode=mode,
                hits=[],
                timing=TimingBreakdown(
                    bm25_ms=0.0,
                    dense_ms=0.0,
                    fusion_ms=0.0,
                    total_ms=elapsed_ms,
                ),
            )

        # Over-fetch component candidates so mid-rank consensus items can enter top_k under RRF.
        candidate_k = min(len(chunks), max(top_k * 4, 50)) if mode == "hybrid" else top_k

        bm25_ms = 0.0
        dense_ms = 0.0
        bm25_results: list[tuple[int, float]] = []
        dense_results: list[tuple[int, float]] = []

        if mode in ("bm25", "hybrid"):
            t0 = time.perf_counter_ns()
            bm25_results = self.index.bm25.search(query, top_k=candidate_k)
            bm25_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        if mode in ("dense", "hybrid"):
            t0 = time.perf_counter_ns()
            dense_results = self.index.dense.search(query, top_k=candidate_k)
            dense_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        t_fuse = time.perf_counter_ns()
        chunk_by_id = {chunks[i].chunk_id: i for i in range(len(chunks))}
        bm25_rank_map = {
            chunks[idx].chunk_id: (pos + 1, score)
            for pos, (idx, score) in enumerate(bm25_results)
        }
        dense_rank_map = {
            chunks[idx].chunk_id: (pos + 1, score)
            for pos, (idx, score) in enumerate(dense_results)
        }

        final_entries: list[tuple[int, float]] = []
        if mode == "bm25":
            final_entries = bm25_results[:top_k]
        elif mode == "dense":
            final_entries = dense_results[:top_k]
        else:
            fused = reciprocal_rank_fusion(
                ranked_lists=[
                    [chunks[idx].chunk_id for idx, _ in bm25_results],
                    [chunks[idx].chunk_id for idx, _ in dense_results],
                ],
                weights=[bm25_weight, dense_weight],
                k=rrf_k,
            )
            final_entries = [
                (chunk_by_id[cid], rrf_score) for cid, rrf_score in fused[:top_k]
            ]

        hits: list[SearchHit] = []
        for out_rank, (chunk_idx, final_score) in enumerate(final_entries, start=1):
            chunk = chunks[chunk_idx]
            b_info = bm25_rank_map.get(chunk.chunk_id)
            d_info = dense_rank_map.get(chunk.chunk_id)
            hits.append(
                SearchHit(
                    rank=out_rank,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    score=final_score,
                    bm25_rank=b_info[0] if b_info else None,
                    dense_rank=d_info[0] if d_info else None,
                    bm25_score=b_info[1] if b_info else None,
                    dense_score=d_info[1] if d_info else None,
                    text=chunk.text,
                    citation=_extract_citation(chunk, query),
                    metadata=chunk.metadata,
                )
            )

        now_ns = time.perf_counter_ns()
        fusion_ms = (now_ns - t_fuse) / 1_000_000.0
        total_ms = (now_ns - t_start) / 1_000_000.0

        return SearchResponse(
            query=query,
            mode=mode,
            hits=hits,
            timing=TimingBreakdown(
                bm25_ms=bm25_ms,
                dense_ms=dense_ms,
                fusion_ms=fusion_ms,
                total_ms=total_ms,
            ),
        )
