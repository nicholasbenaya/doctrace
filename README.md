# DocTrace

Hybrid BM25 + dense vector retrieval engine with Reciprocal Rank Fusion (RRF), character-offset citation grounding, an automated evaluation harness, and an interactive verification workbench.

## Architecture

- **Chunking (`doctrace/indexer.py`):** Splits documents on whitespace/newline boundaries while maintaining exact character spans (`doc.text[start_char:end_char] == chunk.text`) for verifiable citations.
- **Lexical Ranker (`BM25Index`):** Okapi BM25 (`k1=1.5`, `b=0.75`) with Lucene non-negative `log(1 + ...)` IDF so exact error codes, identifiers, and rare flags rank reliably even on small corpora.
- **Dense Semantic Ranker (`OfflineHybridEmbedder` + `DenseIndex`):** Deterministic NumPy SVD over TF-IDF word unigrams plus alphabetic character 4-grams (`Embedder` protocol is pluggable for external embedding APIs or ONNX models).
- **Rank Fusion (`doctrace/retriever.py`):** Reciprocal Rank Fusion (`score(d) = sum_i w_i / (rrf_k + rank_i(d))`, default `rrf_k=60`) with deterministic tie-breaking and per-stage timing breakdown (`bm25_ms`, `dense_ms`, `fusion_ms`, `total_ms`).
- **Evaluation Harness (`doctrace/eval_harness.py`):** Measures `Recall@5`, `MRR`, `p50`/`p95`/`max` latency, and `evaluate_citation_faithfulness` (catching hallucinated chunk references and fabricated numeric claims).
- **Workbench UI (`doctrace/ui/index.html`):** FastAPI-served Light/Dark HTML interface for inspecting RRF rank provenance, verbatim chunk citations (`<dialog>` inspector), live citation verification (`POST /verify`), and the benchmark scorecard.

## Bundled Corpus Benchmark (`12` Markdown Runbooks, `36` Chunks, `12` Cases)

Reproducible command:

```bash
python -m doctrace.benchmark
```

Measured output from [benchmarks/SCORECARD.md](benchmarks/SCORECARD.md):

| Mode | Recall@5 | MRR | Citation Faithfulness | Hallucinated Citations | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.8333 | 0.9583 | 0.7500 | 3 | 0.311 | 0.330 | 0.491 |
| `dense` | 1.0000 | 1.0000 | 1.0000 | 0 | 0.633 | 0.580 | 0.887 |
| `hybrid` | 1.0000 | 0.9583 | 1.0000 | 0 | 0.678 | 0.679 | 0.740 |

## Quickstart

### Local Python 3.12

```bash
pip install -e ".[dev]"
python -m pytest -v
python -m doctrace.benchmark
uvicorn doctrace.api:demo_app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in a browser for the interactive workbench, or `http://127.0.0.1:8000/docs` for the OpenAPI specification.

### Docker Compose

```bash
docker compose up --build
```

## API Endpoints

- `GET /`: Interactive Search, Citation Verifier, and Benchmark Scorecard UI
- `GET /healthz`: Corpus document and chunk counts
- `GET /corpus`: Loaded document list and per-document chunk counts
- `POST /index`: Index or replace `Document` payloads with configurable `chunk_size` and `chunk_overlap`
- `POST /search`: Run `bm25`, `dense`, or `hybrid` RRF search with per-stage timing
- `POST /evaluate`: Evaluate custom `EvalCase` suites across modes
- `POST /verify`: Run `evaluate_citation_faithfulness` on an answer against retrieved hits
- `POST /benchmark/run`: Load the bundled 12-runbook Markdown corpus and run `benchmarks/eval_dataset.json`
