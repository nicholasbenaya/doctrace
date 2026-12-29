from collections.abc import Sequence

from fastapi.testclient import TestClient
import numpy as np
import pytest

from doctrace import (
    CitationClaim,
    CorpusIndex,
    Document,
    Embedder,
    EvalCase,
    HybridRetriever,
    OfflineHybridEmbedder,
    chunk_document,
    create_app,
    evaluate_citation_faithfulness,
    evaluate_mode,
    reciprocal_rank_fusion,
    run_eval_suite,
)


def _build_fixture_corpus() -> tuple[list[Document], list[EvalCase]]:
    docs = [
        # Cluster 1: KMS encryption (2 docs -> s > 1.0)
        Document(
            doc_id="sec_kms",
            title="KMS Envelope Encryption",
            text=(
                "Envelope encryption protects stored credentials using rotating hardware "
                "keys and authenticated ciphertexts before database persistence."
            ),
        ),
        Document(
            doc_id="sec_kms_rot",
            text=(
                "Automated hardware keys rotation rewraps envelope encryption ciphertexts "
                "for stored credentials without service downtime."
            ),
        ),
        # Cluster 2: OIDC federation (2 docs -> s > 1.0)
        Document(
            doc_id="sec_oidc",
            title="OIDC Workload Federation",
            text=(
                "OIDC federation handles service identity authentication through short "
                "lived signed tokens without static secret distribution."
            ),
        ),
        Document(
            doc_id="sec_oidc_jwt",
            text=(
                "Workload OIDC federation verifies signed tokens during service identity "
                "authentication across trust domains."
            ),
        ),
        # Cluster 3: Protobuf deserialization (2 docs -> s > 1.0)
        Document(
            doc_id="proto_wire",
            title="Protobuf Wire Validation",
            text=(
                "Protobuf schema deserialization rejects corrupted binary frames and "
                "oversized varint payloads prior to handler execution."
            ),
        ),
        Document(
            doc_id="proto_codec",
            text=(
                "Strict protobuf schema deserialization guards binary frames against "
                "corrupted varint field tags."
            ),
        ),
        # Cluster 4: Envoy gateway (4 docs -> s > 1.0)
        Document(
            doc_id="net_gw_1",
            text="Envoy upstream gateway connection pool timeout retry policy regulates circuit breakers.",
        ),
        Document(
            doc_id="net_gw_2",
            text="Envoy upstream gateway connection timeout circuit breaker shedding stops retry storms.",
        ),
        Document(
            doc_id="net_gw_3",
            text="Regional envoy gateway connection timeout retry budgets prevent circuit breaker trips.",
        ),
        Document(
            doc_id="net_gw_4",
            text="Tuning envoy upstream gateway connection timeout settings stabilizes circuit breakers.",
        ),
        # Cluster 5: Postgres WAL (4 docs -> s > 1.0)
        Document(
            doc_id="db_wal_1",
            text="Postgres write ahead log checkpoint replication lag increases primary storage disk iops.",
        ),
        Document(
            doc_id="db_wal_2",
            text="Write ahead log replication checkpoint tuning lowers Postgres primary storage disk iops.",
        ),
        Document(
            doc_id="db_wal_3",
            text="Monitoring Postgres write ahead log replication lag prevents checkpoint disk iops spikes.",
        ),
        Document(
            doc_id="db_wal_4",
            text="High write ahead log checkpoint frequency amplifies Postgres storage replication lag.",
        ),
        # Cluster 6: Kafka consumer groups (3 docs -> s > 1.0)
        Document(
            doc_id="mq_1",
            text="Kafka consumer group rebalance pause delays partition offset commits across brokers.",
        ),
        Document(
            doc_id="mq_2",
            text="Partition offset commit retries follow Kafka consumer group rebalance leader election.",
        ),
        Document(
            doc_id="mq_3",
            text="Cooperative sticky assignment shortens Kafka consumer group rebalance partition pauses.",
        ),
        # Cluster 7: Redis cluster slots (5 docs -> s > 1.0)
        Document(
            doc_id="cache_1",
            text="Redis cache cluster slot migration stalls pipeline commands during replica failover.",
        ),
        Document(
            doc_id="cache_2",
            text="Replica failover during Redis cache cluster slot migration redirects pipeline commands.",
        ),
        Document(
            doc_id="cache_3",
            text="Hash tag keys stay pinned throughout Redis cache cluster slot migration failover.",
        ),
        Document(
            doc_id="cache_4",
            text="Redis cache replica failover rebalances cluster slot migration pipeline queues.",
        ),
        Document(
            doc_id="cache_5",
            text="Pipeline commands retry automatically during Redis cache cluster slot failover.",
        ),
        # Disjoint 1-doc incident singletons (orthogonal to the 7 multi-doc clusters, s == 1.0).
        Document(
            doc_id="inc_zx9042",
            text="Code zx9042: chrony oscillator drift.",
        ),
        Document(
            doc_id="inc_qp7719",
            text="Fault qp7719: bond0 sfp28 link flap.",
        ),
        Document(
            doc_id="inc_wal8831",
            text="Bug wal8831: nvdimm supercap module.",
        ),
    ]

    cases = [
        # Morphological queries where exact-word BM25 scores 0.
        EvalCase(
            case_id="morph_kms",
            query="encrypting credential ciphertext",
            relevant_ids=["sec_kms", "sec_kms_rot"],
        ),
        EvalCase(
            case_id="morph_oidc",
            query="authenticating federated identities",
            relevant_ids=["sec_oidc", "sec_oidc_jwt"],
        ),
        EvalCase(
            case_id="morph_proto",
            query="deserializing corrupting protobufs",
            relevant_ids=["proto_wire", "proto_codec"],
        ),
        # Disjoint singleton codes truncated by rank-7 SVD where BM25 scores Rank #1.
        EvalCase(
            case_id="code_zx9042",
            query="zx9042 chrony oscillator",
            relevant_ids=["inc_zx9042"],
        ),
        EvalCase(
            case_id="code_qp7719",
            query="qp7719 bond0 sfp28",
            relevant_ids=["inc_qp7719"],
        ),
        EvalCase(
            case_id="code_wal8831",
            query="wal8831 nvdimm supercap",
            relevant_ids=["inc_wal8831"],
        ),
    ]
    return docs, cases


def test_chunk_document_preserves_exact_char_offsets_and_validates_bounds() -> None:
    text = (
        "  First paragraph covers hybrid lexical and dense vector search.  \n\n"
        "Second paragraph verifies sliding window character offsets and citations.  "
    )
    doc = Document(doc_id="guide", title="Search Guide", text=text, metadata={"tier": 1})
    chunks = chunk_document(doc, chunk_size=60, chunk_overlap=15)

    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.chunk_id == f"guide#{idx}"
        assert doc.text[ch.start_char : ch.end_char] == ch.text
        assert ch.metadata["title"] == "Search Guide"
        assert ch.metadata["tier"] == 1

    assert chunk_document(Document(doc_id="blank", text="   \n\t  ")) == []

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document(doc, chunk_size=50, chunk_overlap=50)


def test_empty_corpus_and_oov_queries_return_empty_hits() -> None:
    index = CorpusIndex()
    retriever = HybridRetriever(index)

    for mode in ("bm25", "dense", "hybrid"):
        empty_resp = retriever.search("distributed consensus", mode=mode)
        assert empty_resp.hits == []
        assert empty_resp.timing.total_ms >= 0.0

    index.add_documents(
        [
            Document(doc_id="d1", text="Raft leader election uses randomized heartbeat timers."),
            Document(doc_id="d2", text="Paxos quorum acceptors persist promised ballot numbers."),
        ]
    )

    for mode in ("bm25", "dense", "hybrid"):
        blank_resp = retriever.search("   ", mode=mode)
        assert blank_resp.hits == []

        oov_resp = retriever.search("zzzzqx9918273", mode=mode)
        assert oov_resp.hits == []

    # Same-batch duplicate doc_id keeps last document without duplicating chunks.
    doc_cnt, chunk_cnt = index.add_documents(
        [
            Document(doc_id="d1", text="stale first version"),
            Document(doc_id="d1", text="Raft leader election uses randomized heartbeat timers."),
        ]
    )
    assert doc_cnt == 2
    assert chunk_cnt == 2

    with pytest.raises(ValueError, match="non-negative"):
        retriever.search("raft", mode="hybrid", bm25_weight=-0.5)
    with pytest.raises(ValueError, match="positive in hybrid mode"):
        retriever.search("raft", mode="hybrid", bm25_weight=0.0, dense_weight=0.0)


def test_custom_pluggable_embedder_protocol() -> None:
    class KeywordAxisEmbedder:
        def embed(self, texts: Sequence[str]) -> np.ndarray:
            rows = []
            for t in texts:
                low = t.lower()
                rows.append(
                    [
                        1.0 if (" canine " in f" {low} " or " dog " in f" {low} ") else 0.0,
                        1.0 if (" feline " in f" {low} " or " cat " in f" {low} ") else 0.0,
                    ]
                )
            return np.array(rows, dtype=np.float64)

    custom = KeywordAxisEmbedder()
    assert isinstance(custom, Embedder)

    index = CorpusIndex(embedder=custom)
    index.add_documents(
        [
            Document(doc_id="pet_dog", text="A loyal canine guards the farmhouse."),
            Document(doc_id="pet_cat", text="A quiet feline sleeps on the windowsill."),
        ]
    )
    retriever = HybridRetriever(index)

    bm25_resp = retriever.search("dog", mode="bm25")
    assert bm25_resp.hits == []

    dense_resp = retriever.search("dog", mode="dense")
    assert len(dense_resp.hits) == 1
    assert dense_resp.hits[0].doc_id == "pet_dog"

    hybrid_resp = retriever.search("dog", mode="hybrid")
    assert hybrid_resp.hits[0].doc_id == "pet_dog"


def test_rrf_mathematical_invariants() -> None:
    list_a = ["c1", "c2", "c3"]
    list_b = ["c2", "c4", "c1"]

    fused = reciprocal_rank_fusion([list_a, list_b], weights=[1.0, 1.0], k=60)
    scores = dict(fused)

    # c2 is rank 2 in A and rank 1 in B; c1 is rank 1 in A and rank 3 in B.
    assert pytest.approx(scores["c2"], rel=1e-12) == (1.0 / 62.0) + (1.0 / 61.0)
    assert pytest.approx(scores["c1"], rel=1e-12) == (1.0 / 61.0) + (1.0 / 63.0)
    assert scores["c2"] > scores["c1"] > scores["c4"] > scores["c3"]

    max_possible = 2.0 / 61.0
    assert all(0.0 < sc <= max_possible for sc in scores.values())

    # Improving c3 from rank 3 to rank 1 in list_a must strictly increase its fused score.
    improved = dict(reciprocal_rank_fusion([["c3", "c1", "c2"], list_b], k=60))
    assert improved["c3"] > scores["c3"]

    # Zeroing one weight collapses cleanly to the other list's exact rank order.
    only_a = [cid for cid, _ in reciprocal_rank_fusion([list_a, list_b], weights=[1.0, 0.0], k=60)]
    assert only_a == list_a

    with pytest.raises(ValueError, match="k must be >= 1"):
        reciprocal_rank_fusion([list_a], k=0)

    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([list_a], weights=[-1.0])


def test_hybrid_rrf_uplift_over_single_mode_baselines_and_latency_bounds() -> None:
    docs, cases = _build_fixture_corpus()
    # Rank-7 SVD captures the 7 multi-doc topic clusters while truncating 1-doc singleton codes.
    index = CorpusIndex(embedder=OfflineHybridEmbedder(n_components=7))
    index.add_documents(docs, chunk_size=500, chunk_overlap=50)
    retriever = HybridRetriever(index)

    summary = run_eval_suite(retriever, cases=cases, modes=("bm25", "dense", "hybrid"), top_k=5)
    bm25_rep = summary.reports["bm25"]
    dense_rep = summary.reports["dense"]
    hybrid_rep = summary.reports["hybrid"]

    assert hybrid_rep.recall_at_5 > bm25_rep.recall_at_5
    assert hybrid_rep.recall_at_5 > dense_rep.recall_at_5
    assert hybrid_rep.mrr > bm25_rep.mrr
    assert hybrid_rep.mrr > dense_rep.mrr
    assert hybrid_rep.recall_at_5 == 1.0
    assert hybrid_rep.mrr >= 0.9

    for rep in (bm25_rep, dense_rep, hybrid_rep):
        assert rep.citation_faithfulness == 1.0
        assert rep.hallucinated_citations == 0
        assert 0.0 <= rep.latency.p50_ms <= rep.latency.p95_ms <= rep.latency.max_ms
        assert rep.latency.p95_ms < 100.0


def test_citation_faithfulness_penalizes_hallucinated_and_unsupported_citations() -> None:
    index = CorpusIndex()
    index.add_documents(
        [
            Document(
                doc_id="auth_policy",
                text="Access tokens expire after 15 minutes and refresh tokens rotate on every exchange.",
            ),
            Document(
                doc_id="rate_limit",
                text="Public API endpoints enforce a burst quota of 120 requests per minute.",
            ),
        ]
    )
    retriever = HybridRetriever(index)
    resp = retriever.search("access tokens expire 15 minutes", mode="hybrid", top_k=2)
    assert len(resp.hits) >= 1
    top_hit = resp.hits[0]
    assert top_hit.doc_id == "auth_policy"

    # Grounded claim citing retrieved chunk scores 1.0.
    grounded = evaluate_citation_faithfulness(
        resp.hits,
        answer_text=f"Access tokens expire after 15 minutes {top_hit.citation.ref}.",
    )
    assert grounded.score == 1.0
    assert grounded.valid_citations == 1
    assert grounded.hallucinated_citations == 0
    assert grounded.unsupported_citations == 0

    # Hallucinated citation ID not present in retrieved hits is caught and penalized.
    hallucinated = evaluate_citation_faithfulness(
        resp.hits,
        claims=[
            CitationClaim(
                claim="Access tokens expire after 15 minutes",
                cited_ids=[top_hit.chunk_id, "ghost_doc:ghost_doc#99"],
            )
        ],
    )
    assert hallucinated.score == 0.5
    assert hallucinated.valid_citations == 1
    assert hallucinated.hallucinated_citations == 1

    # Fabricated number (99 vs 15) against a valid cited ID fails grounding check.
    wrong_number = evaluate_citation_faithfulness(
        resp.hits,
        claims=[
            CitationClaim(
                claim="Access tokens expire after 99 minutes",
                cited_ids=[top_hit.chunk_id],
            )
        ],
    )
    assert wrong_number.score == 0.0
    assert wrong_number.unsupported_citations == 1
    assert wrong_number.hallucinated_citations == 0

    # Claim with zero citations is penalized as unsupported.
    uncited = evaluate_citation_faithfulness(
        resp.hits,
        answer_text="Access tokens expire after 15 minutes.",
    )
    assert uncited.score == 0.0
    assert uncited.unsupported_citations == 1

    # Retriever-only abstention (no hits, no claims/answer_text) scores 1.0; explicit claims with no hits score 0.0.
    abstained = evaluate_citation_faithfulness([])
    assert abstained.score == 1.0
    assert abstained.hallucinated_citations == 0

    unbacked_claim = evaluate_citation_faithfulness(
        [],
        claims=[CitationClaim(claim="Access tokens expire", cited_ids=[top_hit.chunk_id])],
    )
    assert unbacked_claim.score == 0.0
    assert unbacked_claim.hallucinated_citations == 1

    empty_eval = evaluate_mode(retriever, cases=[], mode="hybrid")
    assert empty_eval.num_cases == 0
    assert empty_eval.recall_at_5 == 0.0


def test_fastapi_endpoints_contract() -> None:
    client = TestClient(create_app())

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "documents": 0, "chunks": 0}

    bad_idx = client.post(
        "/index",
        json={
            "documents": [{"doc_id": "d1", "text": "hello world"}],
            "chunk_size": 40,
            "chunk_overlap": 40,
        },
    )
    assert bad_idx.status_code == 422

    docs, cases = _build_fixture_corpus()
    idx_resp = client.post(
        "/index",
        json={
            "documents": [d.model_dump() for d in docs],
            "chunk_size": 500,
            "chunk_overlap": 50,
            "reset": True,
        },
    )
    assert idx_resp.status_code == 200
    assert idx_resp.json()["indexed_documents"] == len(docs)
    assert idx_resp.json()["indexed_chunks"] == len(docs)

    # Re-indexing an existing doc_id without reset replaces its chunks instead of duplicating.
    re_idx = client.post(
        "/index",
        json={
            "documents": [docs[0].model_dump()],
            "chunk_size": 500,
            "chunk_overlap": 50,
            "reset": False,
        },
    )
    assert re_idx.status_code == 200
    assert re_idx.json()["indexed_documents"] == len(docs)
    assert re_idx.json()["indexed_chunks"] == len(docs)

    search_resp = client.post(
        "/search",
        json={
            "query": "zx9042 chrony oscillator",
            "mode": "hybrid",
            "top_k": 3,
            "rrf_k": 60,
        },
    )
    assert search_resp.status_code == 200
    payload = search_resp.json()
    assert payload["hits"][0]["doc_id"] == "inc_zx9042"
    assert payload["hits"][0]["citation"]["ref"] == "[inc_zx9042:inc_zx9042#0]"
    assert payload["timing"]["bm25_ms"] >= 0.0
    assert payload["timing"]["dense_ms"] >= 0.0
    assert payload["timing"]["fusion_ms"] >= 0.0
    assert payload["timing"]["total_ms"] >= 0.0

    eval_resp = client.post(
        "/evaluate",
        json={
            "cases": [c.model_dump() for c in cases],
            "modes": ["bm25", "dense", "hybrid"],
            "top_k": 5,
        },
    )
    assert eval_resp.status_code == 200
    reports = eval_resp.json()["reports"]
    assert set(reports.keys()) == {"bm25", "dense", "hybrid"}
    assert reports["hybrid"]["recall_at_5"] == 1.0
    assert reports["hybrid"]["mrr"] > reports["bm25"]["mrr"]
