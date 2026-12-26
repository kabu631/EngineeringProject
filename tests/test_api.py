import json

import pytest
from fastapi.testclient import TestClient

from conftest import HashEmbedder, OverlapReranker
from hybrid_rag.api import create_app
from hybrid_rag.pipeline import Pipeline, make_generator
from hybrid_rag.ratelimit import RateLimiter
from hybrid_rag.retrieval import Retriever


@pytest.fixture
def client(index, settings):
    reranker = OverlapReranker()
    pipeline = Pipeline(settings, Retriever(index, HashEmbedder(), reranker),
                        make_generator(settings, index, reranker))  # fmt: skip
    with TestClient(create_app(settings, pipeline)) as c:
        yield c


def test_ask_returns_cited_lines_that_the_source_endpoint_can_show(client):
    r = client.post(
        "/api/ask", json={"question": "calendar days after discovery to notify each owner"}
    )
    body = r.json()
    assert r.status_code == 200 and not body["abstained"] and r.headers["x-request-id"]
    c = body["citations"][0]
    src = client.get(
        f"/api/documents/{c['doc_id']}/lines", params={"start": c["start"], "end": c["end"]}
    )
    cited = " ".join(x["text"] for x in src.json()["lines"] if x["cited"])
    assert "45 calendar days" in cited


def test_unrelated_question_abstains(client):
    body = client.post("/api/ask", json={"question": "Best pizza topping?"}).json()
    assert (
        body["abstained"] and body["citations"] == [] and body["answer"].startswith("I don't know")
    )


@pytest.mark.parametrize("payload", [{}, {"question": "  "}, {"question": "x" * 1001}])
def test_bad_questions_are_rejected(client, payload):
    assert client.post("/api/ask", json=payload).status_code == 422


def test_search_modes_and_limits(client):
    ok = client.post("/api/search", json={"query": "widget penalty", "k": 2, "mode": "bm25"})
    assert len(ok.json()["hits"]) == 2
    assert client.post("/api/search", json={"query": "widget", "k": 0}).status_code == 422


def test_unknown_document_page_and_range(client, doc):
    assert client.get("/api/documents/nope/lines?start=0&end=1").status_code == 404
    assert client.get(f"/api/documents/{doc.doc_id}/pages/99.png").status_code == 404
    assert client.get(f"/api/documents/{doc.doc_id}/lines?start=5&end=5").status_code == 422


def test_evals_missing_then_present(client, settings):
    assert client.get("/api/evals").status_code == 404
    (settings.evals_dir / "results").mkdir()
    (settings.evals_dir / "results" / "latest.json").write_text('{"split": "test"}')
    assert client.get("/api/evals").json() == {"split": "test"}


def test_home_and_health(client):
    assert "Eval scoreboard" in client.get("/").text
    assert client.get("/healthz").json()["generator"] == "extractive"


def test_search_can_be_limited_to_chosen_documents(two_rules, settings):
    reranker = OverlapReranker()
    pipeline = Pipeline(settings, Retriever(two_rules, HashEmbedder(), reranker),
                        make_generator(settings, two_rules, reranker))  # fmt: skip
    question = {"question": "calendar days after discovery to notify each owner"}
    with TestClient(create_app(settings, pipeline)) as client:
        everywhere = client.post("/api/ask", json=question).json()["retrieved"]
        assert {h["doc_id"] for h in everywhere} == {"99-cfr-1", "99-cfr-2"}
        only = client.post("/api/ask", json={**question, "doc_ids": ["99-cfr-2"]}).json()
        assert {h["doc_id"] for h in only["retrieved"]} == {"99-cfr-2"}
        # A citation to the other rule must not bring it back in.
        named = {"question": "What does 1.2(b) require?", "doc_ids": ["99-cfr-2"]}
        assert all(
            h["doc_id"] == "99-cfr-2"
            for h in client.post("/api/ask", json=named).json()["retrieved"]
        )
        assert client.post("/api/ask", json={**question, "doc_ids": ["nope"]}).status_code == 404


def test_feedback_is_saved(client, settings):
    body = {"question": "Q?", "answer": "A", "citations": ["99 CFR § 1.2(a)"], "helpful": False,
            "comment": " wrong rule "}  # fmt: skip
    assert client.post("/api/feedback", json=body).status_code == 201
    assert client.post("/api/feedback", json={**body, "comment": "x" * 1001}).status_code == 422
    (row,) = [json.loads(line) for line in settings.feedback_path.read_text().splitlines()]
    assert row["comment"] == "wrong rule" and row["helpful"] is False and row["at"]


def test_too_many_questions_are_turned_away(index, settings):
    settings = settings.model_copy(update={"rate_limit_per_minute": 2})
    reranker = OverlapReranker()
    pipeline = Pipeline(settings, Retriever(index, HashEmbedder(), reranker),
                        make_generator(settings, index, reranker))  # fmt: skip
    with TestClient(create_app(settings, pipeline)) as client:
        codes = [client.post("/api/ask", json={"question": "widget penalty"}) for _ in range(3)]
        assert [r.status_code for r in codes] == [200, 200, 429]
        assert 0 < int(codes[2].headers["retry-after"]) <= 60
        assert client.get("/healthz").status_code == 200


def test_rate_limit_window_slides():
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0])
    assert limiter.retry_after("a") == 0 and limiter.retry_after("b") == 0
    now[0] = 20
    assert limiter.retry_after("a") == 40
    now[0] = 60
    assert limiter.retry_after("a") == 0
