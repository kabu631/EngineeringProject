"""BM25 + vector search -> reciprocal rank fusion -> cross-encoder rerank."""

import time
from collections.abc import Collection, Sequence
from typing import Literal

from .encoders import Embedder, Reranker
from .index import Index
from .types import Chunk, Hit

Mode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]
# At most this many passages are put first because the question cites them by number, so that a
# long section cannot crowd out everything else.
MAX_NAMED = 3
MODES: tuple[Mode, ...] = ("bm25", "vector", "hybrid", "hybrid_rerank")


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """Fuse by rank, not score: BM25 and cosine scores are not on comparable scales."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


def windows(chunk: Chunk, limit: int) -> list[str]:
    """Split a chunk at line ends into passages of about `limit` characters, each under the chunk's
    heading. The cross-encoder was trained on short passages and scores long ones poorly."""
    passages: list[str] = []
    current = ""
    for line in chunk.text.split("\n"):
        if current and len(current) + len(line) >= limit:
            passages.append(current)
            current = ""
        current = f"{current} {line}" if current else line
    passages.append(current)
    return [f"{chunk.heading}\n{p}" if chunk.heading else p for p in passages]


class Retriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder,
        reranker: Reranker,
        *,
        candidates: int = 20,
        rrf_k: int = 60,
        window_chars: int = 400,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.window_chars = window_chars

    def search(
        self,
        query: str,
        k: int,
        mode: Mode = "hybrid_rerank",
        timings: dict[str, float] | None = None,
        doc_ids: Collection[str] | None = None,
    ) -> list[Hit]:
        timings = {} if timings is None else timings
        pool = max(k, self.candidates)
        allowed = self.index.in_documents(doc_ids) if doc_ids else None
        bm25: list[tuple[int, float]] = []
        vector: list[tuple[int, float]] = []

        if mode != "vector":
            t = time.perf_counter()
            bm25 = self.index.bm25.search(query, pool, allowed)
            timings["bm25"] = (time.perf_counter() - t) * 1000
        if mode != "bm25":
            t = time.perf_counter()
            vector = self.index.vector_search(self.embedder.query(query), pool, allowed)
            timings["vector"] = (time.perf_counter() - t) * 1000

        if mode == "bm25":
            ranked = bm25
        elif mode == "vector":
            ranked = vector
        else:
            fused = reciprocal_rank_fusion(
                [[i for i, _ in bm25], [i for i, _ in vector]], self.rrf_k
            )
            ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:pool]

        bm25_ranks = {i: r for r, (i, _) in enumerate(bm25, start=1)}
        vector_ranks = {i: r for r, (i, _) in enumerate(vector, start=1)}
        hits = [
            Hit(self.index.chunks[i], score, bm25_ranks.get(i), vector_ranks.get(i))
            for i, score in ranked
        ]
        if mode == "hybrid_rerank" and hits:
            t = time.perf_counter()
            named = {i for i in self.index.named_in(query) if allowed is None or allowed[i]}
            missing = named - {i for i, _ in ranked}
            hits += [Hit(self.index.chunks[i], 0.0) for i in sorted(missing)]
            named_ids = {self.index.chunks[i].chunk_id for i in named}
            pinned: list[Hit] = []
            passages = [(hit, p) for hit in hits for p in windows(hit.chunk, self.window_chars)]
            scores = self.reranker.score(query, [p for _, p in passages])
            for (hit, _), score in zip(passages, scores, strict=True):
                # A chunk is as relevant as its best passage.
                if hit.rerank_score is None or score > hit.rerank_score:
                    hit.score = hit.rerank_score = score
                hit.named = hit.chunk.chunk_id in named_ids
            hits.sort(key=lambda h: -h.score)
            # A question that cites a paragraph is about that paragraph, whatever the scores say.
            for hit in [h for h in hits if h.named][:MAX_NAMED]:
                hits.remove(hit)
                pinned.append(hit)
            hits = pinned + hits
            timings["rerank"] = (time.perf_counter() - t) * 1000
        return hits[:k]
