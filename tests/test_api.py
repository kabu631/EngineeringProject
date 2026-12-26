import pytest
from fastapi.testclient import TestClient

from conftest import HashEmbedder, OverlapReranker
from hybrid_rag.api import create_app
from hybrid_rag.pipeline import Pipeline, make_generator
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
