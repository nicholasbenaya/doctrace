from __future__ import annotations

import json
from pathlib import Path

from doctrace.eval_harness import run_eval_suite
from doctrace.indexer import CorpusIndex
from doctrace.models import Document, EvalCase, EvalSummary
from doctrace.retriever import HybridRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = ROOT_DIR / "corpus"
DEFAULT_DATASET_PATH = ROOT_DIR / "benchmarks" / "eval_dataset.json"
DEFAULT_SCORECARD_PATH = ROOT_DIR / "benchmarks" / "SCORECARD.md"


def load_markdown_corpus(corpus_dir: Path = DEFAULT_CORPUS_DIR) -> list[Document]:
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    documents: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        lines = raw.splitlines()
        title: str | None = None
        if lines and lines[0].startswith("# "):
            title = lines[0][2:].strip()
            body_lines = [title, *lines[1:]]
            text = "\n".join(body_lines).strip()
        else:
            text = raw
        documents.append(
            Document(
                doc_id=path.stem,
                title=title or path.stem,
                text=text,
                metadata={"source_file": path.name},
            )
        )
    return documents


def load_eval_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in payload]


def run_bundled_benchmark(
    index: CorpusIndex | None = None,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    chunk_size: int = 400,
    chunk_overlap: int = 64,
    top_k: int = 5,
    rrf_k: int = 60,
) -> tuple[CorpusIndex, EvalSummary, list[EvalCase]]:
    corpus = index if index is not None else CorpusIndex()
    docs = load_markdown_corpus(corpus_dir)
    cases = load_eval_dataset(dataset_path)
    corpus.add_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        reset=True,
    )
    retriever = HybridRetriever(corpus)
    summary = run_eval_suite(
        retriever=retriever,
        cases=cases,
        modes=("bm25", "dense", "hybrid"),
        top_k=top_k,
        rrf_k=rrf_k,
    )
    return corpus, summary, cases


def render_scorecard_markdown(
    summary: EvalSummary,
    doc_count: int,
    chunk_count: int,
    case_count: int,
) -> str:
    lines = [
        "# DocTrace Technical Corpus Evaluation Scorecard",
        "",
        f"Corpus: `{doc_count}` Markdown runbooks (`{chunk_count}` indexed chunks) | Benchmark cases: `{case_count}` | `top_k=5`, `rrf_k=60`",
        "",
        "| Mode | Recall@5 | MRR | Citation Faithfulness | Hallucinated Citations | Mean (ms) | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("bm25", "dense", "hybrid"):
        rep = summary.reports[mode]
        lines.append(
            f"| `{mode}` | {rep.recall_at_5:.4f} | {rep.mrr:.4f} | "
            f"{rep.citation_faithfulness:.4f} | {rep.hallucinated_citations} | "
            f"{rep.latency.mean_ms:.3f} | {rep.latency.p50_ms:.3f} | {rep.latency.p95_ms:.3f} |"
        )

    hybrid_rep = summary.reports["hybrid"]
    lines.extend(
        [
            "",
            "## Hybrid Mode Per-Case Breakdown",
            "",
            "| Case ID | Recall@5 | Reciprocal Rank | Citation Faithfulness | Hallucinated | Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in hybrid_rep.cases:
        lines.append(
            f"| `{item.case_id}` | {item.recall_at_5:.4f} | {item.reciprocal_rank:.4f} | "
            f"{item.citation_faithfulness:.4f} | {item.hallucinated_citations} | {item.latency_ms:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    corpus, summary, cases = run_bundled_benchmark()
    report = render_scorecard_markdown(
        summary=summary,
        doc_count=len(corpus.documents),
        chunk_count=len(corpus.chunks),
        case_count=len(cases),
    )
    DEFAULT_SCORECARD_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
