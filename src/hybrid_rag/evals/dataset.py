"""The test set, and the link between its gold quotes and source lines.

Gold evidence is a verbatim quote, not a chunk ID. It is resolved to a line span when the set is
loaded, so the same labels score any chunker, and a quote that is not in the source fails loudly.
"""

import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

from ..types import Document

CATEGORIES = {
    "exact_id": "Exact citation or term",
    "numeric": "Amounts and deadlines",
    "paraphrase": "Plain-language paraphrase",
    "table": "Table lookup",
    "confusable": "Look-alike rules",
    "multi_hop": "Two pieces of evidence",
    "unanswerable": "Unanswerable",
}


@dataclass(slots=True)
class Evidence:
    """One fact the answer needs. Where the regulation states the same fact in several places, each
    place is a span and any of them will do."""

    doc_id: str
    spans: list[tuple[int, int]]


@dataclass(slots=True)
class Case:
    id: str
    split: str  # "dev" is for choosing thresholds and prompts; only "test" is reported
    category: str
    question: str
    answerable: bool
    expected_answer: str
    evidence: list[Evidence] = field(default_factory=list)
    # Every group must be satisfied by at least one of its alternatives.
    must_include: list[list[str]] = field(default_factory=list)


class DatasetError(ValueError):
    pass


def _squash(text: str) -> str:
    """Drop whitespace and hyphens, so line breaks and hyphenation cannot hide a match."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[\s\-‐‑–—|]+", "", text).lower()


class QuoteLocator:
    def __init__(self, doc: Document) -> None:
        self.doc = doc
        self.offsets: list[int] = []
        parts: list[str] = []
        size = 0
        for line in doc.lines:
            squashed = _squash(line.text)
            self.offsets.append(size)
            parts.append(squashed)
            size += len(squashed)
        self.text = "".join(parts)

    def locate(self, quote: str) -> tuple[int, int]:
        needle = _squash(quote)
        at = self.text.find(needle)
        if at < 0:
            raise DatasetError(f"quote not found in {self.doc.doc_id}: {quote!r}")
        if self.text.find(needle, at + 1) >= 0:
            raise DatasetError(f"quote is not unique in {self.doc.doc_id}: {quote!r}")
        first = bisect_right(self.offsets, at) - 1
        last = bisect_right(self.offsets, at + len(needle) - 1) - 1
        return first, last + 1


def load_cases(path: Path, documents: dict[str, Document]) -> list[Case]:
    locators = {doc_id: QuoteLocator(doc) for doc_id, doc in documents.items()}
    cases: list[Case] = []
    errors: list[str] = []
    seen: set[str] = set()
    for row in filter(str.strip, path.read_text().splitlines()):
        data = json.loads(row)
        evidence = data.pop("evidence", [])
        case = Case(**data)
        if case.id in seen:
            errors.append(f"{case.id}: duplicate id")
        seen.add(case.id)
        if case.category not in CATEGORIES:
            errors.append(f"{case.id}: unknown category {case.category}")
        if case.answerable != bool(evidence):
            errors.append(f"{case.id}: answerable cases need evidence, others must have none")
        for e in evidence:
            quotes = [e["quote"]] if isinstance(e["quote"], str) else e["quote"]
            try:
                spans = [locators[e["doc_id"]].locate(quote) for quote in quotes]
                case.evidence.append(Evidence(e["doc_id"], spans))
            except (DatasetError, KeyError) as error:
                errors.append(f"{case.id}: {error}")
        cases.append(case)
    if errors:
        raise DatasetError("\n".join(errors))
    return cases
