"""Build, save and load the index.

Vectors live in one float32 matrix searched exhaustively. At a few thousand chunks that takes well
under a millisecond and is exact; an ANN store would add a service and lose recall.
"""

import hashlib
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import chunk_document
from .config import Settings
from .corpus import load_documents
from .encoders import Embedder
from .lexical import BM25Index, citations, tokenize
from .types import Chunk, Document, Line

log = logging.getLogger(__name__)

# Bump when parsing or chunking code changes in a way that alters the index contents.
INDEX_VERSION = 2


class StaleIndexError(RuntimeError):
    pass


class Index:
    def __init__(
        self, documents: Sequence[Document], chunks: list[Chunk], vectors: np.ndarray
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.documents = {d.doc_id: d for d in documents}
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = BM25Index(chunks)
        # Every citation, and every prefix of it, to the chunks that print it.
        self._by_citation: dict[str, list[int]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            printed = {c for ref in chunk.refs for c in citations(ref.partition("§ ")[2])}
            for key in {key for c in printed for key in tokenize(c)}:
                self._by_citation[key].append(i)

    def named_in(self, query: str) -> list[int]:
        """Chunks holding a section or paragraph that the query cites by number."""
        return list(dict.fromkeys(
            i for c in citations(query) for i in self._by_citation.get(c, [])
        ))  # fmt: skip

    def vector_search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = self.vectors @ query_vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]


def _normalise(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def fingerprint(settings: Settings) -> str:
    manifest = (settings.corpus_dir / "manifest.json").read_bytes()
    parts = [str(INDEX_VERSION), settings.embed_model, settings.chunker,
             str(settings.chunk_max_chars)]  # fmt: skip
    return hashlib.sha256(manifest + "|".join(parts).encode()).hexdigest()[:16]


def _path(settings: Settings) -> Path:
    # One directory per chunker, so the ablation does not overwrite the serving index.
    return settings.index_dir / settings.chunker


def build_index(settings: Settings, embedder: Embedder) -> Index:
    documents = load_documents(settings.corpus_dir)
    chunks = [
        c for d in documents for c in chunk_document(d, settings.chunker, settings.chunk_max_chars)
    ]
    log.info("embedding %d chunks from %d documents", len(chunks), len(documents))
    vectors = _normalise(embedder.passages([c.index_text for c in chunks]))

    out = _path(settings)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", vectors)
    with (out / "chunks.jsonl").open("w") as f:
        f.writelines(json.dumps(c.to_dict()) + "\n" for c in chunks)
    with (out / "documents.jsonl").open("w") as f:
        f.writelines(json.dumps(asdict(d)) + "\n" for d in documents)
    # Written last: its presence marks a complete index.
    (out / "meta.json").write_text(json.dumps({"fingerprint": fingerprint(settings)}))
    return Index(documents, chunks, vectors)


def load_index(settings: Settings) -> Index:
    path = _path(settings)
    try:
        meta = json.loads((path / "meta.json").read_text())
    except FileNotFoundError:
        raise StaleIndexError(f"no index at {path}; run `hybrid-rag index`") from None
    if meta["fingerprint"] != fingerprint(settings):
        raise StaleIndexError(
            f"index at {path} was built from a different corpus or settings; run `hybrid-rag index`"
        )
    documents = []
    with (path / "documents.jsonl").open() as f:
        for row in f:
            data = json.loads(row)
            data["lines"] = [Line(**{**ln, "bbox": tuple(ln["bbox"])}) for ln in data["lines"]]
            documents.append(Document(**data))
    with (path / "chunks.jsonl").open() as f:
        chunks = [Chunk(**json.loads(row)) for row in f]
    return Index(documents, chunks, np.load(path / "vectors.npy"))
