"""Checks on the real PDFs. The regulations check the parser for us: they carry their own tables of
contents and refer to their own paragraphs by number."""

import re
from pathlib import Path

import pdfplumber
import pytest

from hybrid_rag.chunking import (
    _paragraphs,
    _sections,
    join_lines,
    paragraph_spans,
    structure_chunks,
)
from hybrid_rag.corpus import load_documents
from hybrid_rag.evals.dataset import load_cases
from hybrid_rag.generation import make_citation
from hybrid_rag.notices import Notices

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def documents():
    return {d.doc_id: d for d in load_documents(ROOT / "corpus")}


def paragraph_paths(doc) -> list[tuple[str, tuple[str, ...]]]:
    return [
        (s.number, path)
        for s in _sections(doc)
        for p in _paragraphs(doc, s)
        for path in (p.path, p.inner)
        if path
    ]


def test_every_section_in_the_table_of_contents_is_parsed(documents):
    total = 0
    for doc in documents.values():
        part = doc.doc_id.rsplit("-", 1)[1]
        with pdfplumber.open(ROOT / "corpus" / "pdfs" / f"{doc.doc_id}.pdf") as pdf:
            text = "\n".join(page.extract_text() for page in pdf.pages[:3])
        # Contents entries read "314.4 Elements."; headings and cross-references have a "§".
        listed = set(re.findall(rf"(?<!\S)(?<!§ ){part}\.\d+(?= [A-Z][a-z])", text))
        missing = listed - {s.number for s in _sections(doc)}
        assert not missing, doc.doc_id
        total += len(listed)
    assert total > 200


def test_cross_references_resolve_to_parsed_paragraphs(documents):
    """ "paragraph (b)(2) of this section" must name a paragraph we labelled (b)(2)."""
    resolved, missing = 0, set()
    for doc in documents.values():
        known = {(n, path[:i]) for n, path in paragraph_paths(doc) for i in range(1, len(path) + 1)}
        for section in _sections(doc):
            text = join_lines(doc.lines[section.start : section.end])
            for ref in re.findall(r"paragraph ((?:\(\w{1,4}\))+) of this section", text):
                path = tuple(re.findall(r"\((\w+)\)", ref))
                if (section.number, path) in known:
                    resolved += 1
                else:
                    missing.add(section.number + ref)
    assert resolved > 250
    # The regulation's own slip: 164.509(b)(3) says (c)(iv) where it means (c)(1)(iv).
    assert missing == {"164.509(c)(iv)"}


def test_tables_keep_their_row_labels_across_merged_cells(documents):
    text = "\n".join(c.text for c in structure_chunks(documents["45-cfr-164"], 1500))
    assert "Contingency Plan | 164.308(a)(7) | Testing and Revision Procedure (A)" in text


def test_chunks_cover_every_line_of_every_section(documents):
    for doc in documents.values():
        covered = {i for c in structure_chunks(doc, 1500) for i in range(c.start, c.end)}
        for section in _sections(doc):
            missing = set(range(section.start, section.end)) - covered
            assert not missing, (doc.doc_id, section.number)


def test_eval_set_quotes_exist_in_the_documents(documents):
    cases = load_cases(ROOT / "evals" / "dataset.jsonl", documents)
    assert {c.split for c in cases} == {"dev", "test"}
    # Every key fact must be in the reference answer, or a perfect answer could fail the check.
    from hybrid_rag.evals.metrics import has_key_facts

    assert [c.id for c in cases if not has_key_facts(c.expected_answer, c)] == []


@pytest.mark.parametrize(
    ("doc_id", "number", "starts", "ends"),
    [
        ("45-cfr-164", "164.312(a)(2)(iii)", "(iii) Automatic logoff", "time of inactivity."),
        ("29-cfr-541", "541.600(f)", "(f) Hourly rate for computer", "§ 541.400(b)."),
        ("16-cfr-314", "314.4(c)", "(c) Design and implement", None),
    ],
)
def test_a_paragraph_number_finds_exactly_that_paragraph(documents, doc_id, number, starts, ends):
    citation, start, end = paragraph_spans(documents[doc_id])[number]
    text = join_lines(documents[doc_id].lines[start:end])
    assert citation.endswith(number) and text.startswith(starts)
    if ends:
        assert text.endswith(ends)
    else:  # a paragraph with sub-paragraphs includes them, and stops at the next letter
        assert "(8)" in text and "\n(d)" not in text


@pytest.mark.parametrize(
    ("doc_id", "number", "expected"),
    [
        ("29-cfr-541", "541.600(a)(2)", "$684"),
        ("29-cfr-541", "541.600(f)", None),  # the computer rate was not part of the 2024 rule
        ("45-cfr-164", "164.509(a)", "Purl"),
        ("45-cfr-164", "164.312(a)(2)(iii)", None),
        ("45-cfr-160", "160.404(b)(2)(i)", "part 102"),
        ("45-cfr-160", "160.402(a)", None),
    ],
)
def test_notices_appear_on_superseded_text_only(documents, doc_id, number, expected):
    span = paragraph_spans(documents[doc_id])[number]
    cited = make_citation(documents[doc_id], *span)
    found = Notices.from_manifest(ROOT / "corpus").for_citations(documents, [cited])
    assert bool(found) == bool(expected)
    if expected:
        assert expected in found[0].text and found[0].source.startswith("https://")
