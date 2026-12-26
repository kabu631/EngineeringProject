from types import SimpleNamespace as NS

import pytest

from conftest import HashEmbedder, OverlapReranker
from hybrid_rag.generation import (
    ClaudeGenerator,
    ExtractiveGenerator,
    make_citation,
    unsupported_numbers,
)
from hybrid_rag.pipeline import Pipeline
from hybrid_rag.retrieval import Retriever

QUESTION = "How many calendar days after discovery must each owner be notified?"


class FakeClient:
    """Stands in for anthropic.Anthropic; records the request and replays a canned response."""

    def __init__(self, content, stop_reason="end_turn"):
        self.requests = []
        self._response = NS(
            content=content, stop_reason=stop_reason, _request_id="req_1",
            usage=NS(input_tokens=10, output_tokens=5),
        )  # fmt: skip
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self._response


def text(value, *citations):
    return NS(type="text", text=value, citations=list(citations) or None)


def cite(document, start, end):
    return NS(type="content_block_location", document_index=document, start_block_index=start,
              end_block_index=end)  # fmt: skip


@pytest.fixture
def ask(index, settings):
    def run(content, question=QUESTION, **kwargs):
        client = FakeClient(content, **kwargs)
        retriever = Retriever(index, HashEmbedder(), OverlapReranker())
        pipeline = Pipeline(settings, retriever, ClaudeGenerator(index, "m", client=client))
        return pipeline.ask(question), client

    return run


def test_block_citations_map_back_to_printed_lines(ask, doc):
    # First ask only to learn where the evidence sits in the request.
    _, client = ask([text("x")])
    docs = [b for b in client.requests[0]["messages"][0]["content"] if b["type"] == "document"]
    d, blocks = next(
        (i, b["source"]["content"]) for i, b in enumerate(docs)
        if any("45 calendar days" in t["text"] for t in b["source"]["content"])
    )  # fmt: skip
    n = next(i for i, t in enumerate(blocks) if "45 calendar days" in t["text"])

    answer, _ = ask([text("Within 45 days.", cite(d, n, n + 2)), text(" Yes.")])
    (citation,) = answer.citations
    assert not answer.abstained
    assert doc.lines[citation.start].text == "out delay and within 45 calendar days"
    assert (citation.page_start, citation.line_start, citation.line_end) == (1, 8, 9)
    assert citation.url.endswith("#page=1")


def test_uncited_answer_is_withheld(ask):
    answer, _ = ask([text("Within 60 days, I believe.")])
    assert answer.abstained and answer.abstain_reason == "uncited"
    assert "60" not in answer.text


def test_model_abstention_is_recognised_with_either_apostrophe(ask):
    for reply in ("I don't know. The excerpts omit it.", "I don’t know. They omit it."):
        assert ask([text(reply)])[0].abstain_reason == "model_abstained"


def test_refusal_becomes_an_abstention(ask):
    assert ask([], stop_reason="refusal")[0].abstain_reason == "refusal"


def test_no_evidence_never_reaches_the_model(ask):
    answer, client = ask([text("x")], question="Best pizza topping combinations?")
    assert answer.abstain_reason == "no_evidence" and client.requests == []


def test_unsupported_figures_are_flagged(ask):
    answer, _ = ask([text("Within 45 days, or pay $9,999.", cite(0, 0, 1))])
    assert answer.warnings == ["The figure 9999 does not appear in the retrieved text."]


def test_number_check_ignores_thousands_separators(index):
    hits = Retriever(index, HashEmbedder(), OverlapReranker()).search("penalty per widget", 4)
    assert unsupported_numbers("It costs $1234.", hits) == []


def test_a_quoted_paragraph_supports_its_own_numbers(index, doc):
    # A paragraph named in the question can be longer than the chunks that were retrieved.
    cited = make_citation(doc, *index.cited_span(doc.doc_id, "1.2(a)"))
    assert unsupported_numbers(cited.quote, []) != []
    assert unsupported_numbers(cited.quote, [], [cited]) == []


def test_extractive_quotes_the_paragraph_or_abstains(index, doc):
    reranker = OverlapReranker()
    hits = Retriever(index, HashEmbedder(), reranker).search(QUESTION, 4)
    segments, _ = ExtractiveGenerator(index, reranker, 0.0, passages=1).generate(QUESTION, hits)
    assert "45 calendar days" in segments[0].text and segments[0].citations
    segments, _ = ExtractiveGenerator(index, reranker, 99.0).generate(QUESTION, hits)
    assert segments[0].text.startswith("I don't know") and not segments[0].citations
