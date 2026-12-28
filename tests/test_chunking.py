import pytest

from conftest import make_doc
from hybrid_rag.chunking import ParagraphTracker, fixed_chunks, join_lines, structure_chunks


def track(markers):
    """Paths for a marker sequence; a trailing * means the marker is printed in italics."""
    tracker, out = ParagraphTracker(), []
    plain = [m.rstrip("*") for m in markers]
    for i, m in enumerate(markers):
        tracker.push(plain[i], plain[i + 1] if i + 1 < len(plain) else None, m.endswith("*"))
        out.append("".join(tracker.path))
    return out


LETTERS = "abcdefghijklmnopqrstuvwxyz"


@pytest.mark.parametrize(
    ("markers", "last"),
    [
        (["a", "1", "i", "ii", "2", "b"], ["a", "a1", "a1i", "a1ii", "a2", "b"]),
        (["a", "1", "i", "A", "B", "ii"], ["a", "a1", "a1i", "a1iA", "a1iB", "a1ii"]),
        # "(i)" right after "(h)" is a letter, unless "(ii)" follows it.
        ([*LETTERS[:8], "1", "i", "j"], ["h1", "i", "j"]),
        ([*LETTERS[:8], "1", "i", "ii"], ["h1", "h1i", "h1ii"]),
        ([*LETTERS, "aa", "bb"], ["z", "aa", "bb"]),
        # Only the italics tell (a)(1)(i)(A)(2) from (a)(2).
        (["a", "1", "i", "A", "1*", "2*"], ["a1iA1", "a1iA2"]),
        (["a", "1", "i", "A", "1*", "2"], ["a1iA1", "a2"]),
        # Reserved paragraphs leave gaps.
        (["a", "b", "e", "1"], ["b", "e", "e1"]),
        # A numbered list inside an unlettered definition cannot be cited by paragraph.
        (["1", "i", "ii", "2"], ["", "", "", ""]),
    ],
)
def test_paragraph_paths(markers, last):
    assert track(markers)[-len(last) :] == last


@pytest.mark.parametrize(
    "opening", ["(c) Content—(1) Elements. It has:", "(c) Content. (1) It has:"]
)
def test_list_opened_on_its_parents_line_is_tracked(opening):
    doc = make_doc(
        [
            ("§ 1.1 Notice.", "bp"),
            (opening, "p"),
            ("(A) A description;", "p"),
            ("(B) A date.", "p"),
            ("(2) Plain language.", "p"),
        ]
    )
    (chunk,) = structure_chunks(doc)
    assert [r.split("1.1")[1] for r in chunk.refs] == [
        "(c)",
        "(c)(1)",
        "(c)(1)(A)",
        "(c)(1)(B)",
        "(c)(2)",
    ]


def test_chunks_never_cross_sections_and_cover_every_section_line(doc):
    chunks = structure_chunks(doc, max_chars=460)
    covered = [i for c in chunks for i in range(c.start, c.end)]
    assert covered == sorted(set(covered)), "chunks overlap"
    assert set(range(2, len(doc.lines))) <= set(covered), "lines were lost"
    for c in chunks:
        assert sum("§" in line.text for line in doc.lines[c.start : c.end]) <= 1


def test_wrapped_heading_and_citations(doc):
    chunk = next(c for c in structure_chunks(doc, max_chars=2000) if "45 calendar" in c.text)
    assert chunk.heading.endswith("Subpart A—General — § 1.2 Breach notices for widgets.")
    assert chunk.citation == "99 CFR § 1.2"
    assert "99 CFR § 1.2(a)(2)" in chunk.refs


def test_reserved_section_is_kept(doc):
    assert structure_chunks(doc)[-1].text == "§ 1.3 [Reserved]"


def test_hyphenation_is_undone_but_real_hyphens_survive(doc):
    assert "without delay" in join_lines(doc.lines[6:8])
    kept = make_doc(["a covered entity-", "Based program"]).lines
    assert join_lines(kept) == "a covered entity- Based program"


def test_oversized_paragraph_is_split_without_losing_lines():
    doc = make_doc([("§ 1.1 Long.", "bp"), ("(a) Start.", "p"), *["word " * 15 + "end."] * 40])
    chunks = structure_chunks(doc, max_chars=600)
    assert len(chunks) > 3
    assert [i for c in chunks for i in range(c.start, c.end)] == list(range(42))
    assert all(len(c.text) <= 700 for c in chunks)


def test_table_rows_stay_on_separate_lines():
    doc = make_doc(
        [("§ 1.1 Fees.", "bp"), "See the table.", ("Tier | Fee", "tpb"), ("1 | $5", "tp")]
    )
    assert structure_chunks(doc)[0].text.endswith("Tier | Fee\n1 | $5")


def test_fixed_chunks_overlap_and_terminate(doc):
    chunks = fixed_chunks(doc, max_chars=120, overlap=30)
    assert chunks[0].start == 0 and chunks[-1].end == len(doc.lines)
    assert all(
        b.start <= a.end and b.start > a.start for a, b in zip(chunks, chunks[1:], strict=False)
    )


def test_split_table_repeats_its_column_titles():
    rows = [(f"{n} | Industry number {n}", "tp") for n in range(60)]
    doc = make_doc([("§ 1.1 Exempt.", "bp"), ("Code | Industry", "tpb"), *rows])
    first, *rest = structure_chunks(doc, max_chars=500)
    assert "Columns" not in first.heading
    assert rest and all(c.heading.endswith("Columns: Code | Industry") for c in rest)
