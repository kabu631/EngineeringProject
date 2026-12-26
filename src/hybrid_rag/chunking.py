"""Turn parsed lines into chunks.

`structure_chunks` follows the document: a chunk never crosses a section, splits only between
paragraphs, and knows the full legal citation of every paragraph it holds. `fixed_chunks` is the
usual sliding window, kept as the baseline the scoreboard compares against.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .types import Chunk, Document, Line

SECTION_RE = re.compile(r"^§+\s*(\d+\.\d+[a-z]?)\s*(.*)")
SUBPART_RE = re.compile(r"^Subpart\s+([A-Z]+)\s*[—–-]\s*(.*)", re.I)
APPENDIX_RE = re.compile(r"^(?:NON-MANDATORY\s+)?APPENDIX(?:\s+([A-Z]))?\s+(?:TO|OF)\b", re.I)
# "(c) Content of notification—(1) Elements": the first item of a list, on its parent's line.
# Also "(b) Pattern of calls. (1) It is". Only the first sentence is a heading.
INLINE_RE = re.compile(r"[^.]{0,200}?[.:—–]\s?\((1|i|A)\)\s")
MARKERS_RE = re.compile(r"^((?:\([A-Za-z0-9]{1,5}\)\s?)+)")

# A word split across lines, in running text or in a heading set in capitals.
BROKEN_WORD_RE = re.compile(r"[a-z]-\n[a-z]|[A-Z]{2}-\n[A-Z]{2}")

ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii",
         "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx"]  # fmt: skip


def join_lines(lines: Iterable[Line]) -> str:
    """Rebuild running text: undo line-end hyphens, start paragraphs and rows on new lines."""
    out = ""
    previous: Line | None = None
    for line in lines:
        if previous is None:
            out = line.text
        elif line.para_start or line.kind != previous.kind:
            out += "\n" + line.text
        elif out.endswith("‑"):  # a hyphen that belongs to the word, see parsing
            out = out[:-1] + "-" + line.text
        elif BROKEN_WORD_RE.search(f"{out[-3:]}\n{line.text[:2]}"):
            out = out[:-1] + line.text
        else:
            out += " " + line.text
        previous = line
    return out


# --- paragraph citations -------------------------------------------------------------------------


def _ordinal(marker: str, level: int) -> int | None:
    """Position of `marker` in the numbering used at `level` (a, 1, i, A, 1, i, A, 1), 1-based."""
    if level in (1, 4, 7):
        return int(marker) if marker.isdigit() else None
    if level in (2, 5):
        return ROMAN.index(marker) + 1 if marker in ROMAN else None
    letters = marker.lower() if level in (3, 6) and marker.isupper() else marker
    if level in (3, 6) and not marker.isupper():
        return None
    if not (letters.isalpha() and letters.islower() and len(set(letters)) == 1):
        return None
    # a..z, then aa, bb, ... as the CFR does
    return (len(letters) - 1) * 26 + ord(letters[0]) - ord("a") + 1


class ParagraphTracker:
    """Follows CFR paragraph numbering, (a)(1)(i)(A)(1)(i)(A)(1).

    Markers are ambiguous on their own: "(i)" is a letter after (h) but otherwise a numeral, and
    "(2)" may continue the second level or the fifth. The levels already open, the next marker and
    the italics of the lower levels settle it.
    """

    def __init__(self) -> None:
        self.open: list[tuple[int, str]] = []  # (level, marker), outermost first

    @property
    def path(self) -> tuple[str, ...]:
        """The citation suffix. Lists inside an unlettered definition have no citable path."""
        return tuple(m for _, m in self.open) if self.open and self.open[0][0] == 0 else ()

    def push(self, marker: str, following: str | None = None, italic: bool = False) -> None:
        current = dict(self.open)
        deepest = self.open[-1][0] if self.open else -1
        ranked: list[tuple[tuple, int]] = []  # (cost, level), lowest cost wins
        for level in range(8):
            n = _ordinal(marker, level)
            here = _ordinal(current[level], level) if level in current else None
            if n is None or (level == 0 and n > 26 and (here or 0) < 26):  # (aa) only follows (z)
                continue
            wrong_type = (level in (4, 5)) != italic
            if here is not None and n == here + 1:
                # Deeper lists close last, except that "(i)" before "(ii)" opens a new list.
                opens_roman = marker == "i" and following == "ii" and level == 0
                ranked.append(((1 if opens_roman else 0, wrong_type, -level), level))
            elif here is None and level > deepest and n == 1:
                ranked.append(((0.5, wrong_type, level), level))
            elif level > deepest or n > (here or n):  # reserved or missing paragraphs in between
                ranked.append(((2, n - (here or 0), wrong_type), level))
        if ranked:
            level = min(ranked)[1]
            self.open = [(lv, m) for lv, m in self.open if lv < level] + [(level, marker)]


def _markers(text: str) -> list[str]:
    match = MARKERS_RE.match(text)
    return re.findall(r"\(([A-Za-z0-9]+)\)", match.group(1)) if match else []


def _inline_markers(text: str) -> list[str]:
    found = []
    match = MARKERS_RE.match(text)
    at = match.end() if match else 0
    while match := INLINE_RE.match(text, at):
        found.append(match.group(1))
        at = match.end()
    return found


# --- structure-aware chunking --------------------------------------------------------------------


@dataclass(slots=True)
class _Paragraph:
    start: int
    end: int
    path: tuple[str, ...]
    inner: tuple[str, ...] | None = None  # path opened mid-paragraph, "(c) Content—(1) Elements"


@dataclass(slots=True)
class _Section:
    number: str  # "314.4", "Appendix A" or "" for front matter
    heading: str
    subpart: str
    start: int
    body: int  # first line after the heading
    end: int


def _sections(doc: Document) -> list[_Section]:
    sections: list[_Section] = []
    subpart = ""
    lines = doc.lines
    i = 0

    def open_section(number: str, heading: str, start: int, body: int) -> None:
        if sections:
            sections[-1].end = min(sections[-1].end, start)
        sections.append(_Section(number, heading.strip(), subpart, start, body, len(lines)))

    while i < len(lines):
        line = lines[i]
        matched = None
        if line.bold and line.kind == "text":
            for kind, regex in (("section", SECTION_RE), ("subpart", SUBPART_RE),
                                ("appendix", APPENDIX_RE)):  # fmt: skip
                if regex.match(line.text):
                    matched = kind
                    break
        if not matched:
            if not sections:
                open_section("", "", i, i)
            i += 1
            continue
        # Headings wrap; they continue while the type stays bold and no new heading starts.
        j = i + 1
        while (
            j < len(lines)
            and lines[j].bold
            and lines[j].kind == "text"
            and not lines[j].para_start
            and not any(r.match(lines[j].text) for r in (SECTION_RE, SUBPART_RE, APPENDIX_RE))
        ):
            j += 1
        text = join_lines(lines[i:j])
        if matched == "section":
            m = SECTION_RE.match(text)
            open_section(m.group(1), m.group(2), i, j)
        elif matched == "subpart":
            m = SUBPART_RE.match(text)
            subpart = f"Subpart {m.group(1).upper()}—{m.group(2)}"
            if sections:
                sections[-1].end = min(sections[-1].end, i)
        else:
            m = APPENDIX_RE.match(text)
            name = f"Appendix {m.group(1)}" if m.group(1) else "Appendix"
            subpart = ""
            open_section(name, text, i, j)
        i = j
    return [s for s in sections if s.end > s.start]


def _paragraphs(doc: Document, section: _Section) -> list[_Paragraph]:
    """Paragraph spans. A table is one unit, attached to the paragraph path that introduces it."""
    lines = doc.lines
    starts = [section.body]
    for i in range(section.body + 1, section.end):
        table_edge = (lines[i].kind == "table") != (lines[i - 1].kind == "table")
        if table_edge or (lines[i].para_start and lines[i].kind == "text"):
            starts.append(i)
    spans = [(a, b) for a, b in zip(starts, [*starts[1:], section.end], strict=True) if b > a]
    marks = [_markers(lines[a].text) if lines[a].kind == "text" else [] for a, _ in spans]
    inline = [
        _inline_markers(join_lines(lines[a:b])) if ms else []
        for (a, b), ms in zip(spans, marks, strict=True)
    ]
    flat = [m for pair in zip(marks, inline, strict=True) for ms in pair for m in ms]
    definitions = "definition" in section.heading.lower()
    tracker = ParagraphTracker()
    out: list[_Paragraph] = []
    seen = 0

    def advance(markers: list[str], italic: bool) -> tuple[str, ...]:
        nonlocal seen
        for n, m in enumerate(markers):
            seen += 1
            following = flat[seen] if seen < len(flat) else None
            tracker.push(m, following, italic and n == 0)
        return tracker.path

    for (a, b), leading, inner in zip(spans, marks, inline, strict=True):
        if definitions and not leading and lines[a].kind == "text":
            tracker.open.clear()  # each defined term starts its own numbering
        path = advance(leading, lines[a].italic_marker)
        out.append(_Paragraph(a, b, path, advance(inner, False) if inner else None))
    return out


def _split_oversized(doc: Document, p: _Paragraph, limit: int) -> list[_Paragraph]:
    """Split a paragraph longer than the limit at line boundaries, after a sentence if possible."""
    parts: list[_Paragraph] = []
    start, size, last_stop = p.start, 0, None
    i = p.start
    while i < p.end:
        size += len(doc.lines[i].text) + 1
        if size > limit and i > start:
            cut = last_stop if last_stop and last_stop > start else i
            parts.append(_Paragraph(start, cut, p.path, None if parts else p.inner))
            start, size, last_stop, i = cut, 0, None, cut
            continue
        if doc.lines[i].kind == "table" or doc.lines[i].text.rstrip().endswith((".", ";", ":")):
            last_stop = i + 1
        i += 1
    parts.append(_Paragraph(start, p.end, p.path, None if parts else p.inner))
    return parts


def _cite(doc: Document, section: _Section, path: Sequence[str]) -> str:
    title = doc.citation.split(" Part ")[0]
    if not section.number:
        return doc.citation
    if section.number.startswith("Appendix"):
        return f"{doc.citation}, {section.number}"
    return f"{title} § {section.number}" + "".join(f"({p})" for p in path)


def _common_prefix(paths: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    prefix: list[str] = []
    for level in zip(*paths, strict=False):
        if len(set(level)) != 1:
            break
        prefix.append(level[0])
    return tuple(prefix)


def _table_header(lines: Sequence[Line], section_start: int, start: int) -> str:
    """Column titles for a chunk that begins partway through a table."""
    if lines[start].kind != "table" or lines[start].bold:
        return ""
    i = start
    while i > section_start and lines[i - 1].kind == "table" and not lines[i].bold:
        i -= 1
    end = i
    while end < start and lines[end].bold:
        end += 1
    while i > section_start and lines[i - 1].kind == "table" and lines[i - 1].bold:
        i -= 1
    return " ".join(line.text for line in lines[i:end])


def paragraph_spans(doc: Document) -> dict[str, tuple[str, int, int]]:
    """Section and paragraph numbers, lower-cased, to the citation as printed and the
    paragraph's lines, sub-paragraphs included."""
    spans: dict[str, tuple[str, int, int]] = {}
    for section in _sections(doc):
        if not section.number:
            continue
        spans.setdefault(
            section.number.lower(), (_cite(doc, section, ()), section.start, section.end)
        )
        paragraphs = _paragraphs(doc, section)
        for n, p in enumerate(paragraphs):
            for path in filter(None, (p.path, p.inner)):
                end = next(
                    (q.start for q in paragraphs[n + 1 :] if tuple(q.path[: len(path)]) != path),
                    section.end,
                )
                key = section.number + "".join(f"({x})" for x in path)
                spans.setdefault(key.lower(), (_cite(doc, section, path), p.start, end))
    return spans


def structure_chunks(doc: Document, max_chars: int = 1500) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in _sections(doc):
        # The body budget leaves room for the context heading that is indexed with it.
        heading = " — ".join(
            x for x in (doc.citation, doc.title, section.subpart,
                        f"§ {section.number} {section.heading}"
                        if section.number and not section.number.startswith("Appendix")
                        else section.heading) if x
        )  # fmt: skip
        limit = max(400, max_chars - len(heading))
        paragraphs = [
            part for p in _paragraphs(doc, section) for part in _split_oversized(doc, p, limit)
        ]
        groups: list[list[_Paragraph]] = []
        size = 0
        for p in paragraphs:
            length = sum(len(line.text) + 1 for line in doc.lines[p.start : p.end])
            if groups and size + length <= limit:
                groups[-1].append(p)
                size += length
            else:
                groups.append([p])
                size = length
        if not groups:  # heading only, e.g. "[Reserved]"
            groups = [[_Paragraph(section.start, section.end, ())]]
        for n, group in enumerate(groups):
            start = section.start if n == 0 else group[0].start
            end = group[-1].end
            common = _common_prefix([p.path for p in group])
            columns = _table_header(doc.lines, section.start, start)
            paths = [path for p in group for path in (p.path, p.inner) if path is not None]
            refs = list(dict.fromkeys(_cite(doc, section, path) for path in paths))
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{start}-{end}",
                    doc_id=doc.doc_id,
                    citation=_cite(doc, section, common),
                    heading=f"{heading} — Columns: {columns}" if columns else heading,
                    start=start,
                    end=end,
                    text=join_lines(doc.lines[start:end]),
                    refs=refs,
                )
            )
    return chunks


def fixed_chunks(doc: Document, max_chars: int = 1500, overlap: int = 200) -> list[Chunk]:
    """Baseline: a sliding window over lines that ignores structure."""
    chunks: list[Chunk] = []
    lines = doc.lines
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (size + len(lines[end].text) + 1 <= max_chars or end == start):
            size += len(lines[end].text) + 1
            end += 1
        chunks.append(
            Chunk(
                f"{doc.doc_id}:{start}-{end}",
                doc.doc_id,
                doc.citation,
                "",
                start,
                end,
                join_lines(lines[start:end]),
            )  # fmt: skip
        )
        if end == len(lines):
            break
        back = end
        carried = 0
        while back > start + 1 and carried < overlap:
            back -= 1
            carried += len(lines[back].text) + 1
        start = back
    return chunks


def chunk_document(doc: Document, chunker: str, max_chars: int) -> list[Chunk]:
    return (structure_chunks if chunker == "structure" else fixed_chunks)(doc, max_chars)
