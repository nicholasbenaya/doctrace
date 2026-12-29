# Hybrid BM25 and Dense Vector Retrieval with Reciprocal Rank Fusion

Lexical BM25 excels on exact error codes, identifiers, and rare protocol flags (`err_503_upstream_reset`, `wal_level=logical`), whereas dense vector cosine similarity captures morphological variants and conceptual phrasing across paraphrased queries. Neither ranker alone maximizes recall across mixed engineering documentation.

Reciprocal Rank Fusion (RRF) merges candidate rankings purely by rank position rather than incompatible raw score scales: `score(d) = sum_i weight_i / (rrf_k + rank_i(d))` with default constant `rrf_k = 60`. Consensus chunks ranked high by both lexical and semantic indexes naturally rise above single-ranker outliers.

Every returned chunk must carry verbatim character offsets (`start_char`, `end_char`) and a `[doc_id:chunk_id]` citation coordinate so downstream evaluation checks catch fabricated numeric claims or hallucinated references.
