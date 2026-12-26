from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Line:
    """One printed line of a source PDF, in reading order."""

    page: int  # 1-based page in the PDF file
    line: int  # 1-based line on that page, reading order
    text: str
    bbox: tuple[float, float, float, float]  # x0, top, x1, bottom in PDF points
    kind: str = "text"  # "text" | "table"
    bold: bool = False
    para_start: bool = False
    italic_marker: bool = False  # starts with an italic "(1)", the CFR's fifth outline level


@dataclass(slots=True)
class Document:
    doc_id: str
    citation: str  # e.g. "16 CFR Part 314"
    title: str
    url: str
    lines: list[Line] = field(default_factory=list)


@dataclass(slots=True)
class Chunk:
    """A contiguous run of source lines: doc.lines[start:end]."""

    chunk_id: str
    doc_id: str
    citation: str  # most specific citation that covers the chunk, e.g. "16 CFR § 314.4(c)"
    heading: str
    start: int
    end: int
    text: str
    refs: list[str] = field(default_factory=list)  # every paragraph citation in the chunk

    @property
    def index_text(self) -> str:
        """What the retrievers see: the body plus the context a bare paragraph is missing."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None
    named: bool = False  # the question cites a paragraph of this chunk by number


@dataclass(slots=True)
class Citation:
    """A pointer to exact source lines. `start`/`end` index doc.lines, end exclusive."""

    doc_id: str
    citation: str
    start: int
    end: int
    page_start: int
    line_start: int
    page_end: int
    line_end: int
    quote: str
    url: str


@dataclass(slots=True, frozen=True)
class Notice:
    """The cited text is printed in the official edition but is not the whole story today."""

    text: str
    source: str
    noted: str  # date someone last checked it


@dataclass(slots=True)
class Segment:
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass(slots=True)
class Answer:
    question: str
    segments: list[Segment]
    abstained: bool
    # Why there is no answer: "no_evidence" | "model_abstained" | "uncited" | "refusal"
    abstain_reason: str | None
    generator: str
    hits: list[Hit]
    warnings: list[str] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments).strip()

    @property
    def citations(self) -> list[Citation]:
        seen: dict[tuple[str, int, int], Citation] = {}
        for segment in self.segments:
            for c in segment.citations:
                seen.setdefault((c.doc_id, c.start, c.end), c)
        return list(seen.values())
