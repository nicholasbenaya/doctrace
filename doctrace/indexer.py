from collections import Counter
from collections.abc import Sequence
import math
import re
from typing import Protocol, runtime_checkable

import numpy as np

from doctrace.models import Chunk, Document

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def chunk_document(
    doc: Document,
    chunk_size: int = 400,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    text = doc.text
    n = len(text)
    chunks: list[Chunk] = []
    cursor = 0
    idx = 0

    while cursor < n:
        raw_end = min(cursor + chunk_size, n)
        if raw_end < n:
            split_at = text.rfind(" ", cursor + chunk_overlap + 1, raw_end)
            if split_at == -1:
                split_at = text.rfind("\n", cursor + chunk_overlap + 1, raw_end)
            if split_at > cursor:
                raw_end = split_at

        # Preserve doc.text[start_char:end_char] == chunk.text after trimming whitespace.
        start = cursor
        while start < raw_end and text[start].isspace():
            start += 1
        end = raw_end
        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            meta = dict(doc.metadata)
            if doc.title is not None:
                meta.setdefault("title", doc.title)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{idx}",
                    doc_id=doc.doc_id,
                    text=text[start:end],
                    start_char=start,
                    end_char=end,
                    metadata=meta,
                )
            )
            idx += 1

        if raw_end >= n:
            break
        cursor = max(raw_end - chunk_overlap, cursor + 1)

    return chunks


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class OfflineHybridEmbedder:
    # shortcut: SVD fits in-memory dense TF-IDF (fine up to ~10k chunks), upgrade to ONNX/API embeddings for large corpora.
    def __init__(
        self,
        n_components: int = 16,
        char_ngram_weight: float = 0.4,
        singular_power: float = 0.75,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be at least 1")
        self.n_components = n_components
        self.char_ngram_weight = char_ngram_weight
        self.singular_power = singular_power
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.empty(0, dtype=np.float64)
        self._vt: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._singular_weights: np.ndarray = np.empty(0, dtype=np.float64)

    def _extract_features(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for tok in tokenize(text):
            w_key = f"w:{tok}"
            counts[w_key] = counts.get(w_key, 0.0) + 1.0
            # Restrict char n-grams to alphabetic words so numeric error codes do not collide.
            if len(tok) >= 4 and tok.isalpha():
                padded = f"<{tok}>"
                for i in range(len(padded) - 3):
                    c_key = f"c:{padded[i : i + 4]}"
                    counts[c_key] = counts.get(c_key, 0.0) + self.char_ngram_weight
        return counts

    def fit(self, texts: Sequence[str]) -> "OfflineHybridEmbedder":
        if not texts:
            self._vocab = {}
            self._idf = np.empty(0, dtype=np.float64)
            self._vt = np.empty((0, 0), dtype=np.float64)
            self._singular_weights = np.empty(0, dtype=np.float64)
            return self

        doc_feats = [self._extract_features(t) for t in texts]
        df_counter: Counter[str] = Counter()
        for feats in doc_feats:
            df_counter.update(feats.keys())

        sorted_terms = sorted(df_counter.keys())
        self._vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        n_docs = len(texts)
        n_vocab = len(sorted_terms)
        if n_vocab == 0:
            self._idf = np.empty(0, dtype=np.float64)
            self._vt = np.empty((0, 0), dtype=np.float64)
            self._singular_weights = np.empty(0, dtype=np.float64)
            return self

        self._idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counter[t])) + 1.0 for t in sorted_terms],
            dtype=np.float64,
        )
        mat = self._tfidf_matrix(doc_feats)
        _, s, vt = np.linalg.svd(mat, full_matrices=False)
        valid = s > 1e-12
        s = s[valid]
        vt = vt[valid]
        r = min(self.n_components, len(s))
        vt_r = vt[:r].copy()
        # Stabilize singular vector signs so projections match across LAPACK builds.
        if r > 0:
            pivot_cols = np.argmax(np.abs(vt_r), axis=1)
            signs = np.sign(vt_r[np.arange(r), pivot_cols])
            signs[signs == 0.0] = 1.0
            vt_r *= signs[:, np.newaxis]

        self._vt = vt_r
        self._singular_weights = s[:r] ** self.singular_power
        return self

    def _tfidf_matrix(self, doc_feats: Sequence[dict[str, float]]) -> np.ndarray:
        n_vocab = len(self._vocab)
        mat = np.zeros((len(doc_feats), n_vocab), dtype=np.float64)
        for row_idx, feats in enumerate(doc_feats):
            for term, raw_tf in feats.items():
                col_idx = self._vocab.get(term)
                if col_idx is not None and raw_tf > 0.0:
                    mat[row_idx, col_idx] = (1.0 + math.log(raw_tf)) * self._idf[col_idx]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        nonzero = norms.squeeze(-1) > 1e-12
        mat[nonzero] /= norms[nonzero]
        return mat

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            width = max(len(self._singular_weights), 1)
            return np.zeros((0, width), dtype=np.float64)
        if not self._vocab or len(self._singular_weights) == 0:
            return np.zeros((len(texts), 1), dtype=np.float64)

        doc_feats = [self._extract_features(t) for t in texts]
        q_tfidf = self._tfidf_matrix(doc_feats)
        projected = (q_tfidf @ self._vt.T) * self._singular_weights
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        nonzero = norms.squeeze(-1) > 1e-12
        projected[nonzero] /= norms[nonzero]
        return projected


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 1.0
        self._idf: dict[str, float] = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}

    def build(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        n_docs = len(self._chunks)
        self._doc_lens = []
        self._idf = {}
        self._postings = {}
        if n_docs == 0:
            self._avgdl = 1.0
            return

        df: Counter[str] = Counter()
        for doc_idx, chunk in enumerate(self._chunks):
            tokens = tokenize(chunk.text)
            self._doc_lens.append(len(tokens))
            tf_map = Counter(tokens)
            for term, tf in tf_map.items():
                df[term] += 1
                self._postings.setdefault(term, []).append((doc_idx, tf))

        total_len = sum(self._doc_lens)
        self._avgdl = max(total_len / n_docs, 1.0)
        # Lucene log(1 + ...) variant avoids negative IDF on terms appearing in >50% of small corpora.
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if not self._chunks or top_k < 1:
            return []
        q_terms = Counter(tokenize(query))
        if not q_terms:
            return []

        scores: dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl

        for term, q_weight in q_terms.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self._postings[term]:
                dl = self._doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                term_score = idf * ((tf * (k1 + 1.0)) / denom) * q_weight
                scores[doc_idx] = scores.get(doc_idx, 0.0) + term_score

        ranked = sorted(
            ((idx, sc) for idx, sc in scores.items() if sc > 1e-12),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_k]


class DenseIndex:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or OfflineHybridEmbedder()
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.size == 0:
            return arr
        out = arr.copy()
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        nonzero = norms.squeeze(-1) > 1e-12
        out[nonzero] /= norms[nonzero]
        out[~nonzero] = 0.0
        return out

    def build(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._matrix = np.empty((0, 0), dtype=np.float64)
            return

        texts = [c.text for c in self._chunks]
        fit_fn = getattr(self.embedder, "fit", None)
        if callable(fit_fn):
            fit_fn(texts)
        self._matrix = self._l2_normalize(self.embedder.embed(texts))

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if not self._chunks or self._matrix.size == 0 or top_k < 1:
            return []
        if not query.strip():
            return []

        q_vec = self._l2_normalize(self.embedder.embed([query]))[0]
        if np.linalg.norm(q_vec) <= 1e-12:
            return []

        sims = self._matrix @ q_vec
        candidates = [
            (int(idx), float(score))
            for idx, score in enumerate(sims)
            if float(score) > 1e-9
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        return candidates[:top_k]


class CorpusIndex:
    # shortcut: holds corpus chunks in process memory, swap to DuckDB/SQLite persistence when corpus outgrows RAM.
    def __init__(
        self,
        embedder: Embedder | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.bm25 = BM25Index(k1=bm25_k1, b=bm25_b)
        self.dense = DenseIndex(embedder=embedder)
        self._documents: dict[str, Document] = {}
        self._chunks: list[Chunk] = []

    @property
    def documents(self) -> list[Document]:
        return list(self._documents.values())

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add_documents(
        self,
        documents: Sequence[Document],
        chunk_size: int = 400,
        chunk_overlap: int = 64,
        reset: bool = False,
    ) -> tuple[int, int]:
        if reset:
            self._documents.clear()
            self._chunks.clear()

        deduped_docs = list({doc.doc_id: doc for doc in documents}.values())
        incoming_ids = {doc.doc_id for doc in deduped_docs}
        if incoming_ids and not reset:
            self._chunks = [c for c in self._chunks if c.doc_id not in incoming_ids]

        for doc in deduped_docs:
            self._documents[doc.doc_id] = doc
            self._chunks.extend(
                chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            )

        self.bm25.build(self._chunks)
        self.dense.build(self._chunks)
        return len(self._documents), len(self._chunks)
