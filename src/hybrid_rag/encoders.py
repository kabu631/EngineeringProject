"""ONNX encoders (CPU, no torch). Loaded lazily so unit tests never need the weights."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .config import Settings


class Embedder(Protocol):
    def passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class FastEmbedder:
    def __init__(self, settings: Settings) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(settings.embed_model, cache_dir=str(settings.model_cache_dir))

    def passages(self, texts: Sequence[str]) -> np.ndarray:
        # Batches are padded to their longest text, so group texts of similar length.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = self._model.passage_embed([texts[i] for i in order], batch_size=16)
        out = np.vstack(list(vectors)).astype(np.float32)
        return out[np.argsort(order)]

    def query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, settings: Settings) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(
            settings.rerank_model, cache_dir=str(settings.model_cache_dir)
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        # Batches are padded to their longest text, so group texts of similar length.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        scores = [0.0] * len(texts)
        ranked = self._model.rerank(query, [texts[i] for i in order], batch_size=16)
        for i, score in zip(order, ranked, strict=True):
            scores[i] = float(score)
        return scores
