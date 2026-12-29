from fastapi import FastAPI

from doctrace.eval_harness import run_eval_suite
from doctrace.indexer import CorpusIndex
from doctrace.models import (
    EvalSummary,
    EvaluateRequest,
    IndexRequest,
    IndexResponse,
    SearchRequest,
    SearchResponse,
)
from doctrace.retriever import HybridRetriever


def create_app(index: CorpusIndex | None = None) -> FastAPI:
    corpus = index if index is not None else CorpusIndex()
    retriever = HybridRetriever(corpus)

    api = FastAPI(title="DocTrace Hybrid Search & Eval API", version="0.1.0")
    api.state.corpus = corpus
    api.state.retriever = retriever

    @api.get("/healthz")
    def healthz() -> dict[str, int | str]:
        return {
            "status": "ok",
            "documents": len(corpus.documents),
            "chunks": len(corpus.chunks),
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

    return api


app = create_app()
