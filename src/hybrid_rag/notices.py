"""Known differences between the printed edition and the law in force.

The printed CFR keeps struck-down text until the agency amends it. Answers are faithful to the
print, so a citation to such a passage carries a notice. Notices are written by hand in
corpus/manifest.json, each with a source and the
date it was checked. They are not exhaustive."""

import re
from collections.abc import Iterable
from pathlib import Path

from .chunking import join_lines
from .corpus import read_manifest
from .types import Citation, Document, Notice


class Notices:
    def __init__(self, by_document: dict[str, list[tuple[re.Pattern, Notice]]]) -> None:
        self._by_document = by_document

    @classmethod
    def from_manifest(cls, corpus_dir: Path) -> "Notices":
        return cls({
            entry["doc_id"]: [
                (re.compile(n["pattern"], re.I), Notice(n["text"], n["source"], n["noted"]))
                for n in entry.get("notices", [])
            ]
            for entry in read_manifest(corpus_dir)
        })  # fmt: skip

    def for_citations(
        self, documents: dict[str, Document], citations: Iterable[Citation]
    ) -> list[Notice]:
        found: dict[str, Notice] = {}
        for c in citations:
            rules = self._by_document.get(c.doc_id)
            if not rules:
                continue
            # A citation can be one line of a sentence, so look at the whole paragraphs it touches.
            lines = documents[c.doc_id].lines
            start, end = c.start, c.end
            while start > 0 and not lines[start].para_start:
                start -= 1
            while end < len(lines) and not lines[end].para_start:
                end += 1
            text = f"{c.citation}\n{join_lines(lines[start:end])}"
            for pattern, notice in rules:
                if pattern.search(text):
                    found.setdefault(notice.text, notice)
        return list(found.values())
