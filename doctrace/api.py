from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from doctrace.benchmark import (
    load_eval_dataset,
    load_markdown_corpus,
    run_bundled_benchmark,
)
from doctrace.eval_harness import evaluate_citation_faithfulness, run_eval_suite
from doctrace.indexer import CorpusIndex
from doctrace.models import (
    CitationFaithfulnessResult,
    EvalSummary,
    EvaluateRequest,
    IndexRequest,
    IndexResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from doctrace.retriever import HybridRetriever

_UI_INDEX_PATH = Path(__file__).resolve().parent / "ui" / "index.html"


class BenchmarkRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load_into_index: bool = True
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)


class VerifyCitationsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_text: str
    hits: list[SearchHit] = Field(default_factory=list)
    support_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


def create_app(index: CorpusIndex | None = None) -> FastAPI:
    corpus = index if index is not None else CorpusIndex()
    retriever = HybridRetriever(corpus)

    api = FastAPI(title="DocTrace Hybrid Search & Eval API", version="0.1.0")
    api.state.corpus = corpus
    api.state.retriever = retriever

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def workbench_ui() -> HTMLResponse:
        if not _UI_INDEX_PATH.is_file():
            return HTMLResponse("<h1>DocTrace UI not found</h1>", status_code=404)
        return HTMLResponse(_UI_INDEX_PATH.read_text(encoding="utf-8"))

    @api.get("/healthz")
    def healthz() -> dict[str, int | str]:
        return {
            "status": "ok",
            "documents": len(corpus.documents),
            "chunks": len(corpus.chunks),
        }

    @api.get("/corpus")
    def get_corpus() -> dict[str, Any]:
        chunk_counts: dict[str, int] = {}
        for ch in corpus.chunks:
            chunk_counts[ch.doc_id] = chunk_counts.get(ch.doc_id, 0) + 1
        items = [
            {
                "doc_id": doc.doc_id,
                "title": doc.title or doc.doc_id,
                "chunks": chunk_counts.get(doc.doc_id, 0),
                "source_file": doc.metadata.get("source_file"),
            }
            for doc in corpus.documents
        ]
        return {
            "documents": len(corpus.documents),
            "chunks": len(corpus.chunks),
            "items": items,
        }

    @api.post("/index", response_model=IndexResponse)
    def index_documents(req: IndexRequest) -> IndexResponse:
        doc_count, chunk_count = corpus.add_documents(
            documents=req.documents,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            reset=req.reset,
        )
        return IndexResponse(
            indexed_documents=doc_count,
            indexed_chunks=chunk_count,
        )

    @api.post("/search", response_model=SearchResponse)
    def search_documents(req: SearchRequest) -> SearchResponse:
        return retriever.search(
            query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            rrf_k=req.rrf_k,
            bm25_weight=req.bm25_weight,
            dense_weight=req.dense_weight,
        )

    @api.post("/evaluate", response_model=EvalSummary)
    def evaluate_retrieval(req: EvaluateRequest) -> EvalSummary:
        return run_eval_suite(
            retriever=retriever,
            cases=req.cases,
            modes=req.modes,
            top_k=req.top_k,
            rrf_k=req.rrf_k,
        )

    @api.post("/verify", response_model=CitationFaithfulnessResult)
    def verify_citations(req: VerifyCitationsRequest) -> CitationFaithfulnessResult:
        return evaluate_citation_faithfulness(
            hits=req.hits,
            answer_text=req.answer_text,
            support_threshold=req.support_threshold,
        )

    @api.post("/benchmark/run")
    def run_benchmark_endpoint(req: BenchmarkRunRequest | None = None) -> dict[str, Any]:
        opts = req or BenchmarkRunRequest()
        target_index = corpus if opts.load_into_index else None
        bench_corpus, summary, cases = run_bundled_benchmark(
            index=target_index,
            top_k=opts.top_k,
            rrf_k=opts.rrf_k,
        )
        return {
            "indexed_documents": len(bench_corpus.documents),
            "indexed_chunks": len(bench_corpus.chunks),
            "dataset_cases": len(cases),
            "evaluation": summary.model_dump(),
        }

    return api


def create_demo_app() -> FastAPI:
    corpus = CorpusIndex()
    docs = load_markdown_corpus()
    corpus.add_documents(docs, chunk_size=400, chunk_overlap=64, reset=True)
    # Touch dataset path early so missing benchmark assets fail fast at container boot.
    _ = load_eval_dataset()
    return create_app(index=corpus)


app = create_app()
demo_app = create_demo_app()
