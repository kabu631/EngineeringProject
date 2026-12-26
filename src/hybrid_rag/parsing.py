"""Parse Code of Federal Regulations PDFs into lines in reading order.

What a plain text dump gets wrong here, and this module handles:
- two-column pages, interrupted by full-width tables;
- running heads and page numbers mixed into the text;
- part PDFs that begin and end with pieces of the neighbouring parts;
- a table of contents that repeats every section title;
- tables whose rows wrap, and whose blank cells mean "same as above";
- words split at line ends, where only some of the hyphens are real.

Line numbers count every printed line on the page, so they match the page a reader sees.
"""

import re
from collections import Counter
from pathlib import Path

import pdfplumber

from .types import Line

# Page geometry, in points. It is the same in every CFR volume.
BODY = (126.0, 170.0, 492.0, 711.0)
LEFT, RIGHT = 132.0, 312.0  # column edges
GUTTER = (303.0, 311.0)
INDENT = 4.0

APPENDIX_HEAD_RE = re.compile(r"\bAPPENDIX\b.*\b(?:TO|OF)\b", re.I)


def _clean(text: str) -> str:
    text = text.replace("‘‘", "“").replace("’’", "”")
    text = re.sub(r"(§+)\s*(?=\d)", r"\1 ", text)
    text = re.sub(r"\s*\.{4,}\s*", " ", text)  # table leaders
    return re.sub(r"\s+", " ", text).strip()


class _Row:
    """Words that share a baseline within one column."""

    def __init__(self, words: list[dict]) -> None:
        self.words = words = sorted(words, key=lambda w: w["x0"])
        self.x0 = self.words[0]["x0"]
        self.x1 = self.words[-1]["x1"]
        self.top = min(w["top"] for w in words)
        self.bottom = max(w["bottom"] for w in words)
        chars = [c for w in words for c in w["chars"]]
        self.font, self.size = Counter(
            (c["fontname"].split("+")[-1], round(c["size"], 1)) for c in chars
        ).most_common(1)[0][0]
        # "(1)" with an italic numeral; the parentheses themselves can be either.
        self.italic_marker = chars[0]["text"] == "(" and "Italic" in chars[1]["fontname"]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return tuple(round(v, 1) for v in (self.x0, self.top, self.x1, self.bottom))

    @property
    def text(self) -> str:
        return _clean(" ".join(w["text"] for w in self.words))


def _rows(words: list[dict]) -> list[_Row]:
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"] + w["bottom"]) / 2):
        middle = (w["top"] + w["bottom"]) / 2
        if rows:
            last = rows[-1]
            anchor = sum((x["top"] + x["bottom"]) / 2 for x in last) / len(last)
            if middle - anchor < 3.5:
                last.append(w)
                continue
        rows.append([w])
    return [_Row(r) for r in rows]


def _is_full_width(row: _Row) -> bool:
    """Something is printed in the gutter, which column text never does."""
    return any(w["x0"] < GUTTER[1] - 1 and w["x1"] > GUTTER[0] + 1 for w in row.words)


# --- tables --------------------------------------------------------------------------------------


class _Table:
    def __init__(self, lines: list[dict], seps: list[float]) -> None:
        self.x0 = min(ln["x0"] for ln in lines)
        self.x1 = max(ln["x1"] for ln in lines)
        self.top = min(ln["top"] for ln in lines)
        self.bottom = max(ln["bottom"] for ln in lines)
        self.seps = seps  # x of the vertical rules between columns
        self.rules = sorted({round(ln["top"]) for ln in lines if ln["x1"] - ln["x0"] > 20})

    def holds(self, w: dict) -> bool:
        middle = (w["top"] + w["bottom"]) / 2
        return (
            self.top - 1 <= middle <= self.bottom + 1
            and self.x0 - 4 <= w["x0"]
            and w["x1"] <= self.x1 + 4
        )


def _tables(page) -> list[_Table]:
    """Regions bounded by ruling lines. CFR tables have horizontal rules plus column rules."""
    rules = [ln for ln in page.lines if BODY[1] - 6 < ln["top"] < BODY[3]]
    zones: dict[str, list[dict]] = {"left": [], "right": [], "full": []}
    wide = [ln for ln in rules if ln["x0"] < GUTTER[0] - 5 and ln["x1"] > GUTTER[1] + 5]
    spans = [(ln["top"], ln["bottom"]) for ln in wide]
    for ln in rules:
        horizontal = ln["x1"] - ln["x0"] > 20
        vertical = ln["bottom"] - ln["top"] > 3
        if not (horizontal or vertical):
            continue
        if ln in wide or spans and min(s[0] for s in spans) - 2 <= ln["top"]:
            zones["full"].append(ln)
        else:
            zones["left" if ln["x1"] < GUTTER[1] else "right"].append(ln)

    out = []
    for lines in zones.values():
        lines.sort(key=lambda ln: ln["top"])
        groups: list[list[dict]] = []
        for ln in lines:
            if groups and ln["top"] - max(x["bottom"] for x in groups[-1]) < 14:
                groups[-1].append(ln)
            else:
                groups.append([ln])
        for g in groups:
            seps = sorted({round(x["x0"]) for x in g if x["x1"] - x["x0"] < 2})
            if not seps:  # a footnote or signature rule, not a table
                continue
            merged = [s for i, s in enumerate(seps) if i == 0 or s - seps[i - 1] > 3]
            out.append(_Table(g, merged))
    return out


def _table_lines(
    table: _Table, words: list[dict], page: int, carry: dict[str, list[str]]
) -> list[Line]:
    """One Line per printed row. Cells are joined with " | "; blank leading cells are filled from
    the row above, because "Disaster Recovery Plan (R)" means nothing without its standard.
    `carry` remembers the last row per column header, for tables that continue on the next page."""
    edges = [table.x0, *[s for s in table.seps if s - table.x0 > 4]]
    rows = _rows(words)
    header_bottom = _header_bottom(table, rows)
    # Where text starts in each column; anything further right is a wrapped cell.
    body = [
        w for r in rows if r.bottom > header_bottom and not _spans_table(r, table) for w in r.words
    ]
    base = [
        min((w["x0"] for w in body if edge - 1 <= w["x0"]
             and (i + 1 == len(edges) or w["x0"] < edges[i + 1])), default=edge)
        for i, edge in enumerate(edges)
    ]  # fmt: skip
    lines: list[Line] = []
    header = " ".join(r.text for r in rows if r.bottom <= header_bottom)
    above = carry.get(header, [""] * len(edges))
    for row in rows:
        cells: list[list[dict]] = [[] for _ in edges]
        for w in row.words:
            cells[max(i for i, e in enumerate(edges) if w["x0"] >= e - 1 or i == 0)].append(w)
        texts = [_clean(" ".join(w["text"] for w in c)) for c in cells]
        filled = [i for i, t in enumerate(texts) if t]
        if not filled:
            continue
        in_header = row.bottom <= header_bottom
        spans_all = _spans_table(row, table)
        wrapped = (
            bool(lines)
            and not in_header
            and not spans_all
            and all(cells[i][0]["x0"] > base[i] + INDENT for i in filled)
        )
        if spans_all:
            text = row.text
            above = [""] * len(edges)
        elif in_header or wrapped:
            text = " | ".join(t for t in texts if t)
        else:
            if not texts[0]:
                texts = [t or a for t, a in zip(texts, above, strict=True)]
            above = texts
            text = " | ".join(t for t in texts if t)
        lines.append(Line(page, 0, text, row.bbox, "table", bold=in_header, para_start=not wrapped))
    carry[header] = above
    return lines


def _header_bottom(table: _Table, rows: list[_Row]) -> float:
    """The column titles sit between the first two horizontal rules."""
    if len(table.rules) > 1:
        return table.rules[1] + 1
    return rows[0].top - 1


def _spans_table(row: _Row, table: _Table) -> bool:
    """A centred sub-heading such as "Physical Safeguards", printed across the columns."""
    left, right = row.x0 - table.x0, table.x1 - row.x1
    crosses = any(row.x0 < s < row.x1 for s in table.seps)
    return crosses and left > 20 and abs(left - right) < 12


# --- pages ---------------------------------------------------------------------------------------


def _is_heading(row: _Row, previous_heading: bool) -> bool:
    if "Schlbk-Bold" in row.font and row.size > 7.5:
        return True
    if "AvantGarde" in row.font and row.size > 9.5:
        return True
    # Appendix titles are set in small capitals rather than bold.
    text = row.text
    if text.isupper() and len(text) > 6 and not text.startswith(("AUTHORITY", "SOURCE", "[")):
        return bool(APPENDIX_HEAD_RE.search(text)) or previous_heading
    return False


def _parse_page(page, number: int, carry: dict[str, list[str]]) -> list[Line]:
    words = page.within_bbox(BODY).extract_words(
        x_tolerance=1.5, y_tolerance=2, return_chars=True, use_text_flow=False
    )
    tables = _tables(page)
    table_words: list[list[dict]] = [[] for _ in tables]
    prose = []
    for w in words:
        owner = next((i for i, t in enumerate(tables) if t.holds(w)), None)
        (prose if owner is None else table_words[owner]).append(w)

    # Full-width items cut the page into bands; each band reads left column, then right.
    full_rows = [r for r in _rows(prose) if _is_full_width(r)]
    in_full = {id(w) for r in full_rows for w in r.words}
    items: list[tuple[int, int, float, object]] = []  # (band, column, top, item)
    cuts = sorted(
        [r.top for r in full_rows]
        + [t.top for t in tables if t.x0 < GUTTER[0] - 5 and t.x1 > GUTTER[1] + 5]
    )

    def band(top: float) -> int:
        return sum(c <= top + 0.5 for c in cuts) * 2

    for r in full_rows:
        items.append((band(r.top) - 1, 0, r.top, r))
    for i, t in enumerate(tables):
        wide = t.x0 < GUTTER[0] - 5 and t.x1 > GUTTER[1] + 5
        column = 0 if wide or t.x0 < GUTTER[0] else 1
        items.append((band(t.top) - 1 if wide else band(t.top), column, t.top, (t, i)))
    for column in (0, 1):
        side = [
            w for w in prose
            if id(w) not in in_full and (w["x0"] >= GUTTER[0]) == bool(column)
        ]  # fmt: skip
        for r in _rows(side) if side else []:
            items.append((band(r.top), column, r.top, r))
    items.sort(key=lambda item: item[:3])

    out: list[Line] = []
    heading = False
    for _, column, _, item in items:
        if isinstance(item, tuple):
            table, i = item
            if table_words[i]:
                out += _table_lines(table, table_words[i], number, carry)
            heading = False
            continue
        heading = _is_heading(item, heading)
        indented = item.x0 > (RIGHT if column else LEFT) + INDENT
        text = item.text
        if heading:
            indented = bool(re.match(r"§|PART \d|Subpart [A-Z]", text)) or (
                bool(APPENDIX_HEAD_RE.search(text)) and not (out and out[-1].bold)
            )
        line = Line(number, 0, text, item.bbox, "text", heading, indented, item.italic_marker)
        out.append(line)
    for n, line in enumerate(out, start=1):
        line.line = n
    return out


# --- documents -----------------------------------------------------------------------------------


def _trim_to_part(lines: list[Line], part: str) -> list[Line]:
    """Keep only this part, and drop its table of contents."""
    heading = re.compile(rf"PART {part}\s*[—–-]")
    start = next((i for i, ln in enumerate(lines) if ln.bold and heading.match(ln.text)), None)
    if start is None:
        raise ValueError(f"PART {part} heading not found")
    following = re.compile(r"PART \d+\s*[—–-]|PARTS \d|(?:SUB)?CHAPTER ")
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            if lines[i].bold and following.match(lines[i].text)
        ),
        len(lines),
    )
    lines = lines[start:end]
    # The contents list runs from "Sec." to the authority note.
    toc = next((i for i, ln in enumerate(lines[:40]) if ln.text == "Sec."), None)
    if toc is not None:
        after = next(i for i in range(toc, len(lines)) if lines[i].text.startswith("AUTHORITY"))
        lines = lines[:toc] + lines[after:]
    return lines


def _mark_hard_hyphens(lines: list[Line]) -> None:
    """A line-end hyphen may be typesetting ("dis-/closure") or spelling ("self-/insured"). The rest
    of the document decides; hyphens that belong to the word become U+2011."""
    text = " ".join(ln.text for ln in lines).lower()
    plain = Counter(re.findall(r"[a-z]+", text))
    # A lookahead, so "out-of-date" counts both "out-of" and "of-date".
    hyphenated = Counter(re.findall(r"(?<![a-z])(?=([a-z]+-[a-z]+))", text))
    for line, following in zip(lines, lines[1:], strict=False):
        tail = re.search(r"([A-Za-z]+)-$", line.text)
        head = re.match(r"[a-z]+", following.text)
        if tail and head:
            first, second = tail.group(1).lower(), head.group(0)
            if hyphenated[f"{first}-{second}"] > plain[first + second]:
                line.text = line.text[:-1] + "‑"


def parse_pdf(path: Path, part: str) -> list[Line]:
    lines: list[Line] = []
    carry: dict[str, list[str]] = {}
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            lines += _parse_page(page, number, carry)
            page.close()  # pdfplumber caches every object on the page
    lines = _trim_to_part(lines, part)
    _mark_hard_hyphens(lines)
    return lines
