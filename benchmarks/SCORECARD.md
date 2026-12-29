# DocTrace Technical Corpus Evaluation Scorecard

Corpus: `12` Markdown runbooks (`36` indexed chunks) | Benchmark cases: `12` | `top_k=5`, `rrf_k=60`

| Mode | Recall@5 | MRR | Citation Faithfulness | Hallucinated Citations | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.8333 | 0.9583 | 0.7500 | 3 | 0.311 | 0.330 | 0.491 |
| `dense` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.633 | 0.580 | 0.887 |
| `hybrid` | 1.0000 | 0.9583 | 1.0000 | 0 | 0.678 | 0.679 | 0.740 |

## Hybrid Mode Per-Case Breakdown

| Case ID | Recall@5 | Reciprocal Rank | Citation Faithfulness | Hallucinated | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `morph_kms_rewrap` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.746 |
| `morph_oidc_federated` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.647 |
| `morph_kafka_assignor` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.717 |
| `morph_k8s_evicting` | 1.0000 | 0.5000 | 1.0000 | 0 | 0.726 |
| `morph_tls_stapled` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.666 |
| `morph_proto_decoding` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.596 |
| `exact_envoy_503` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.704 |
| `exact_wal_logical` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.693 |
| `exact_redis_crossslot` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.638 |
| `exact_outbox_skip_locked` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.735 |
| `exact_token_bucket` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.660 |
| `hybrid_rrf_formula` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.612 |
