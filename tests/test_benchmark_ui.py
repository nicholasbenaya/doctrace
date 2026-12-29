from fastapi.testclient import TestClient

from doctrace.api import create_app, create_demo_app
from doctrace.benchmark import (
    load_eval_dataset,
    load_markdown_corpus,
    render_scorecard_markdown,
    run_bundled_benchmark,
)


def test_bundled_corpus_and_benchmark_metrics() -> None:
    docs = load_markdown_corpus()
    cases = load_eval_dataset()
    assert len(docs) == 12
    assert len(cases) == 12

    corpus, summary, _ = run_bundled_benchmark()
    assert len(corpus.documents) == 12
    assert len(corpus.chunks) >= 24

    bm25_rep = summary.reports["bm25"]
    dense_rep = summary.reports["dense"]
    hybrid_rep = summary.reports["hybrid"]

    assert hybrid_rep.recall_at_5 == 1.0
    assert hybrid_rep.recall_at_5 > bm25_rep.recall_at_5
    assert hybrid_rep.citation_faithfulness == 1.0
    assert hybrid_rep.hallucinated_citations == 0
    assert dense_rep.recall_at_5 == 1.0

    md = render_scorecard_markdown(
        summary=summary,
        doc_count=len(corpus.documents),
        chunk_count=len(corpus.chunks),
        case_count=len(cases),
    )
    assert "DocTrace Technical Corpus Evaluation Scorecard" in md
    assert "`hybrid`" in md


def test_workbench_ui_and_benchmark_endpoints() -> None:
    client = TestClient(create_app())

    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "DocTrace" in home.text
    assert 'name="color-scheme"' in home.text

    empty_corpus = client.get("/corpus")
    assert empty_corpus.status_code == 200
    assert empty_corpus.json() == {"documents": 0, "chunks": 0, "items": []}

    bench_resp = client.post("/benchmark/run", json={"load_into_index": True, "top_k": 5, "rrf_k": 60})
    assert bench_resp.status_code == 200
    bench_data = bench_resp.json()
    assert bench_data["indexed_documents"] == 12
    assert bench_data["dataset_cases"] == 12
    assert bench_data["evaluation"]["reports"]["hybrid"]["recall_at_5"] == 1.0

    loaded_corpus = client.get("/corpus")
    assert loaded_corpus.status_code == 200
    assert loaded_corpus.json()["documents"] == 12

    search_resp = client.post(
        "/search",
        json={"query": "err_503_upstream_reset retry_budget", "mode": "hybrid", "top_k": 3},
    )
    assert search_resp.status_code == 200
    hits = search_resp.json()["hits"]
    assert hits[0]["doc_id"] == "01-envoy-circuit-breaking"

    verify_ok = client.post(
        "/verify",
        json={
            "answer_text": f"Envoy fails fast with x-envoy-overloaded {hits[0]['citation']['ref']}.",
            "hits": hits,
        },
    )
    assert verify_ok.status_code == 200
    assert verify_ok.json()["hallucinated_citations"] == 0

    verify_bad = client.post(
        "/verify",
        json={
            "answer_text": "Envoy retries 999 times [ghost_doc:ghost_doc#0].",
            "hits": hits,
        },
    )
    assert verify_bad.status_code == 200
    assert verify_bad.json()["hallucinated_citations"] == 1
    assert verify_bad.json()["score"] == 0.0


def test_demo_app_preloads_bundled_corpus() -> None:
    demo_client = TestClient(create_demo_app())
    health = demo_client.get("/healthz")
    assert health.status_code == 200
    payload = health.json()
    assert payload["documents"] == 12
    assert payload["chunks"] >= 24
