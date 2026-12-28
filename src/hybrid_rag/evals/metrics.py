"""Metrics that need no LLM: retrieval, citations, key facts and abstention."""

import math
import random
import re
from collections.abc import Sequence

from ..types import Answer, Hit
from .dataset import Case, Evidence


def covers(hit: Hit, evidence: Evidence) -> bool:
    """The chunk holds at least half of the lines of one of the evidence's spans."""
    chunk = hit.chunk
    return chunk.doc_id == evidence.doc_id and any(
        (min(chunk.end, end) - max(chunk.start, start)) * 2 >= end - start
        for start, end in evidence.spans
    )


def first_ranks(hits: Sequence[Hit], evidence: Sequence[Evidence]) -> list[int | None]:
    """For each piece of evidence, the 1-based rank of the first chunk that covers it."""
    return [
        next((rank for rank, hit in enumerate(hits, start=1) if covers(hit, e)), None)
        for e in evidence
    ]


def retrieval_metrics(hits: Sequence[Hit], case: Case, k: int) -> dict[str, float]:
    ranks = first_ranks(hits, case.evidence)
    found = [r for r in ranks if r is not None]
    top = [r for r in found if r <= k]
    # nDCG where each piece of evidence counts once, at the first chunk that covers it. Pieces that
    # share a chunk share its rank, so they collapse into one gain in both sums.
    gains = set(found)
    dcg = sum(1 / math.log2(rank + 1) for rank in gains)
    ideal = sum(1 / math.log2(i + 2) for i in range(len(gains) + len(ranks) - len(found)))
    return {
        "recall_at_k": len(top) / len(ranks),
        "hit_at_1": float(bool(found) and min(found) == 1),
        "mrr": 1 / min(found) if found else 0.0,
        "ndcg": dcg / ideal,
    }


def _plain(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.sub(r"[\s\-‐‑–—]+", " ", text)


def _contains(text: str, fact: str) -> bool:
    # Bounded on both sides so "30" is not found inside "130" or "30.5".
    return bool(re.search(rf"(?<![\w.]){re.escape(_plain(fact))}(?!\w|\.\d)", text))


def has_key_facts(answer: str, case: Case) -> bool:
    text = _plain(answer)
    return all(any(_contains(text, alt) for alt in group) for group in case.must_include)


def cites_evidence(answer: Answer, case: Case) -> bool:
    return any(
        c.doc_id == e.doc_id and min(c.end, end) > max(c.start, start)
        for c in answer.citations
        for e in case.evidence
        for start, end in e.spans
    )


def answer_metrics(answer: Answer, case: Case) -> dict[str, float]:
    if not case.answerable:
        return {"abstained": float(answer.abstained)}
    return {
        "abstained": float(answer.abstained),
        "key_facts": float(not answer.abstained and has_key_facts(answer.text, case)),
        "cites_evidence": float(not answer.abstained and cites_evidence(answer, case)),
    }


def mean_ci(values: Sequence[float], resamples: int = 2000) -> dict[str, float | int]:
    """Mean with a 95% bootstrap interval. Seeded, so reruns print the same scoreboard."""
    n = len(values)
    if not n:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return {
        "mean": sum(values) / n,
        "low": means[int(0.025 * resamples)],
        "high": means[int(0.975 * resamples) - 1],
        "n": n,
    }
