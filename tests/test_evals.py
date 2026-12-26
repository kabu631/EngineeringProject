import json

import pytest

from conftest import make_doc
from hybrid_rag.chunking import fixed_chunks, structure_chunks
from hybrid_rag.evals.dataset import Case, DatasetError, Evidence, QuoteLocator, load_cases
from hybrid_rag.evals.metrics import has_key_facts, mean_ci, retrieval_metrics
from hybrid_rag.types import Hit


def case(**kwargs):
    base = dict(id="q", split="test", category="numeric", question="?", answerable=True,
                expected_answer="")  # fmt: skip
    return Case(**{**base, **kwargs})


def test_quote_is_located_across_hyphenation(doc):
    assert QuoteLocator(doc).locate("without delay and within 45 calendar days of discovery") == (
        6,
        9,
    )


def test_missing_and_ambiguous_quotes_fail_loudly(doc):
    with pytest.raises(DatasetError, match="not found"):
        QuoteLocator(doc).locate("within 46 calendar days")
    with pytest.raises(DatasetError, match="not unique"):
        QuoteLocator(make_doc(["same text", "same text"])).locate("same text")


def test_load_cases_reports_every_problem(tmp_path, doc):
    rows = [
        dict(id="a", split="dev", category="numeric", question="?", answerable=True,
             expected_answer="", evidence=[{"doc_id": doc.doc_id, "quote": "nope"}]),
        dict(id="a", split="dev", category="odd", question="?", answerable=True,
             expected_answer=""),
    ]  # fmt: skip
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(DatasetError) as error:
        load_cases(path, {doc.doc_id: doc})
    for expected in ("not found", "duplicate id", "unknown category", "need evidence"):
        assert expected in str(error.value)


@pytest.mark.parametrize("chunker", [structure_chunks, fixed_chunks])
def test_gold_labels_score_any_chunker(doc, chunker):
    start, end = QuoteLocator(doc).locate("within 45 calendar days of discovery")
    c = case(evidence=[Evidence(doc.doc_id, [(start, end)])])
    hits = [Hit(chunk, 0.0) for chunk in chunker(doc, 460)]
    m = retrieval_metrics(hits, c, k=len(hits))
    assert m["recall_at_k"] == 1 and 0 < m["mrr"] <= 1


def test_retrieval_metrics_by_hand(doc):
    chunks = {c.start: c for c in fixed_chunks(doc, 1, 0)}  # one line per chunk
    c = case(evidence=[Evidence(doc.doc_id, [(3, 4)]), Evidence(doc.doc_id, [(7, 8)])])
    hits = [Hit(chunks[i], 0.0) for i in (0, 3, 5, 7)]  # evidence at ranks 2 and 4
    m = retrieval_metrics(hits, c, k=3)
    assert m["recall_at_k"] == 0.5 and m["mrr"] == 0.5 and m["hit_at_1"] == 0
    assert m["ndcg"] == pytest.approx((1 / 1.58496 + 1 / 2.32193) / (1 + 1 / 1.58496), abs=1e-4)
    assert retrieval_metrics(hits[:1], c, k=3)["ndcg"] == 0


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("You have 30 days, or $1,234.", True),
        ("You have thirty days, or $1234.", True),
        ("You have 130 days, or $1,234.", False),
        ("You have 30 days, or $1,234,567.", False),
        ("You have 30 days.", False),
    ],
)
def test_key_facts(answer, ok):
    assert has_key_facts(answer, case(must_include=[["30 days", "thirty days"], ["$1,234"]])) is ok


def test_mean_ci_is_deterministic_and_ordered():
    a = mean_ci([1, 0, 1, 1, 0, 1])
    assert a == mean_ci([1, 0, 1, 1, 0, 1]) and a["low"] <= a["mean"] <= a["high"]


def test_evidence_stated_twice_counts_from_either_place(doc):
    chunks = {c.start: c for c in fixed_chunks(doc, 1, 0)}
    c = case(evidence=[Evidence(doc.doc_id, [(3, 4), (7, 8)])])
    assert retrieval_metrics([Hit(chunks[7], 1.0)], c, k=6)["recall_at_k"] == 1
