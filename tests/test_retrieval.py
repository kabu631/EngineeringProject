from conftest import HashEmbedder, OverlapReranker
from hybrid_rag.lexical import tokenize
from hybrid_rag.retrieval import Retriever, reciprocal_rank_fusion, windows


def test_tokenizer_keeps_legal_identifiers_whole():
    assert tokenize("§ 164.312(a)(2)(iv)") == [
        "164.312", "164.312(a)", "164.312(a)(2)", "164.312(a)(2)(iv)",
    ]  # fmt: skip
    assert tokenize("$51,744 for 2.5 years") == ["51744", "2.5", "year"]


def test_rrf_rewards_agreement_over_a_single_first_place():
    fused = reciprocal_rank_fusion([[1, 2], [3, 2]])
    assert max(fused, key=fused.get) == 2


def test_bm25_finds_a_paragraph_by_its_citation(index):
    best, _ = index.bm25.search("what does 1.2(b) say", 1)[0]
    assert "99 CFR § 1.2(b)" in index.chunks[best].refs


def test_bm25_without_usable_terms_returns_nothing(index):
    assert index.bm25.search("what is the", 5) == []


def test_every_mode_ranks_and_rerank_records_both_ranks(index):
    retriever = Retriever(index, HashEmbedder(), OverlapReranker(), candidates=4)
    query = "within how many calendar days after discovery must each owner be notified"
    for mode in ("bm25", "vector", "hybrid", "hybrid_rerank"):
        hits = retriever.search(query, 3, mode)
        assert "45 calendar days" in hits[0].chunk.text, mode
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert hits[0].bm25_rank == 1 and hits[0].vector_rank and hits[0].rerank_score == hits[0].score


def test_windows_cover_the_chunk_and_repeat_the_heading(index):
    chunk = max(index.chunks, key=lambda c: len(c.text))
    parts = windows(chunk, 60)
    assert len(parts) > 1
    assert all(p.startswith(chunk.heading + "\n") for p in parts)
    bodies = " ".join(p.removeprefix(chunk.heading + "\n") for p in parts)
    assert bodies == chunk.text.replace("\n", " ")


def test_a_chunk_scores_as_its_best_window(index):
    class LastWins:
        def score(self, query, texts):
            return [float("1.2(b)" in t) for t in texts]

    query = "calendar days after discovery"
    for limit in (40, 10_000):
        hits = Retriever(
            index, HashEmbedder(), LastWins(), candidates=4, window_chars=limit
        ).search(query, 4)
        for hit in hits:
            assert hit.score == max(LastWins().score(query, windows(hit.chunk, limit)))


def test_a_cited_paragraph_comes_first_whatever_the_reranker_says(index):
    class Contrary:
        def score(self, query, texts):
            return [-float("Penalty" in t) for t in texts]

    retriever = Retriever(index, HashEmbedder(), Contrary(), candidates=1)
    top = retriever.search("What does 99 CFR 1.2(b) require?", 3)[0]
    assert top.named and "99 CFR § 1.2(b)" in top.chunk.refs
    assert not any(h.named for h in retriever.search("What does 99 CFR 1.9(b) require?", 3))
