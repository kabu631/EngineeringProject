import re
import zlib

import numpy as np
import pytest

from hybrid_rag.chunking import structure_chunks
from hybrid_rag.config import Settings
from hybrid_rag.index import Index, _normalise
from hybrid_rag.types import Document, Line


def make_doc(rows, doc_id="99-cfr-1", part="1", per_page=10) -> Document:
    """rows: text, or (text, flags) where flags contains any of b(old), p(aragraph), t(able)."""
    lines = []
    for i, row in enumerate(rows):
        text, flags = row if isinstance(row, tuple) else (row, "")
        lines.append(
            Line(
                page=i // per_page + 1,
                line=i % per_page + 1,
                text=text,
                bbox=(50, 50 + 10 * i, 200, 59 + 10 * i),
                kind="table" if "t" in flags else "text",
                bold="b" in flags,
                para_start="p" in flags,
            )
        )
    return Document(
        doc_id, f"99 CFR Part {part}", "Test Rule", f"https://example.gov/{doc_id}", lines
    )


BREACH_RULE = [
    ("PART 1—TEST RULE", "b"),
    ("Subpart A—General", "b"),
    ("§ 1.1 Purpose.", "bp"),
    ("This part protects widgets.", "p"),
    ("§ 1.2 Breach notices for", "bp"),
    ("widgets.", "b"),
    ("(a) Timing. Notify each owner with-", "p"),
    "out delay and within 45 calendar days",
    "of discovery.",
    ("(1) The Commission must be told", "p"),
    "if 500 or more owners are affected.",
    ("(2) Keep records for 3 years.", "p"),
    ("(b) Penalty. A violation costs", "p"),
    "$1,234 per widget.",
    ("§ 1.3 [Reserved]", "bp"),
]


class HashEmbedder:
    """Bag of hashed words: similar texts get similar vectors, with no weights to download."""

    def _one(self, text):
        v = np.zeros(256, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[zlib.crc32(word.encode()) % 256] += 1
        return v / max(np.linalg.norm(v), 1e-9)

    def passages(self, texts):
        return np.vstack([self._one(t) for t in texts])

    def query(self, text):
        return self._one(text)


class OverlapReranker:
    """Score = shared words minus two, so an unrelated text scores below zero."""

    def score(self, query, texts):
        q = set(re.findall(r"[a-z0-9]{4,}", query.lower()))
        return [len(q & set(re.findall(r"[a-z0-9]{4,}", t.lower()))) - 2.0 for t in texts]


@pytest.fixture
def doc():
    return make_doc(BREACH_RULE)


@pytest.fixture
def index(doc):
    chunks = structure_chunks(doc, max_chars=460)
    return Index([doc], chunks, _normalise(HashEmbedder().passages([c.index_text for c in chunks])))


@pytest.fixture
def two_rules(doc):
    """The same rule published twice, as part 1 and part 2."""
    rows = [
        (ln.text.replace("§ 1.", "§ 2."), "b" * ln.bold + "p" * ln.para_start) for ln in doc.lines
    ]
    docs = [doc, make_doc(rows, "99-cfr-2", "2")]
    chunks = [c for d in docs for c in structure_chunks(d, max_chars=460)]
    return Index(docs, chunks, _normalise(HashEmbedder().passages([c.index_text for c in chunks])))


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None, evals_dir=tmp_path, index_dir=tmp_path / "index",
        feedback_path=tmp_path / "feedback.jsonl",
        generator="extractive", min_rerank_score=-1.5, extractive_min_score=0.0,
    )  # fmt: skip
