"""Render evals/results/latest.json into the README, between two markers."""

from pathlib import Path

from .dataset import CATEGORIES

START, END = "<!-- scoreboard:start -->", "<!-- scoreboard:end -->"

CONFIG_NAMES = {
    ("structure", "bm25"): "BM25 only",
    ("structure", "vector"): "Vector only",
    ("structure", "hybrid"): "Hybrid (RRF)",
    ("structure", "hybrid_rerank"): "**Hybrid + rerank (serving)**",
    ("fixed", "hybrid_rerank"): "Hybrid + rerank, fixed-size chunks",
}
ANSWER_ROWS = [
    ("correctness", "Correctness", "LLM judge vs. reference answer"),
    ("faithfulness", "Faithfulness", "LLM judge: claims supported by the retrieved text"),
    ("answer_relevancy", "Answer relevancy", "LLM judge"),
    ("key_facts", "Key facts present", "every required amount, date or term is in the answer"),
    ("cites_evidence", "Cites the right lines", "a citation overlaps the gold lines"),
    ("answered", "Answered when it should", "answerable questions not refused"),
    ("correct_abstention", "Says “I don't know” when it should", "unanswerable questions"),
]


def _ms(value: float) -> str:
    return "<1 ms" if value < 1 else f"{value:.0f} ms"


def _pct(m: dict) -> str:
    return f"{m['mean'] * 100:.0f}%"


def _ci(m: dict) -> str:
    return f"{m['low'] * 100:.0f}–{m['high'] * 100:.0f}"


def render(result: dict) -> str:
    corpus, retrieval = result["corpus"], result["retrieval"]
    k = retrieval["k"]
    out = [
        f"_{result['dataset']['total']} hand-labelled questions, scored on the "
        f"{result['dataset']['splits'][result['split']]} in the held-out `{result['split']}` "
        f"split · {corpus['documents']} regulations, {corpus['pages']} PDF pages, "
        f"{corpus['chunks']} chunks · run {result['generated_at'][:10]}_",
        "",
        f"**Retrieval** ({retrieval['n']} answerable questions)",
        "",
        f"| Configuration | Recall@{k} (95% CI) | Hit@1 | MRR | nDCG@20 | p50 latency |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in retrieval["rows"]:
        m = row["metrics"]
        out.append(
            f"| {CONFIG_NAMES[(row['chunker'], row['mode'])]} "
            f"| {_pct(m['recall_at_k'])} ({_ci(m['recall_at_k'])}) | {_pct(m['hit_at_1'])} "
            f"| {m['mrr']['mean']:.2f} | {m['ndcg']['mean']:.2f} "
            f"| {_ms(row['latency_ms_p50'])} |"
        )
    columns = [("structure", "bm25"), ("structure", "vector"), ("structure", "hybrid_rerank")]
    out += [
        "",
        f"Recall@{k} by question type:",
        "",
        "| Question type | n | BM25 | Vector | Hybrid + rerank |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, name in CATEGORIES.items():
        cells = [retrieval["recall_by_category"]["/".join(c)].get(key) for c in columns]
        if cells[0]:
            out.append(f"| {name} | {cells[0]['n']} | " + " | ".join(map(_pct, cells)) + " |")

    if answers := result.get("answers"):
        label = {
            "claude": "Claude, with API-verified line citations",
            "extractive": "extractive fallback, no LLM: quotes the best passages verbatim",
        }[answers["generator"]]
        out += ["", f"**Answers** ({label})", "",
                "| Metric | Score | 95% CI | n | How it is measured |",
                "|---|---:|---:|---:|---|"]  # fmt: skip
        for key, name, how in ANSWER_ROWS:
            if key in answers["metrics"]:
                m = answers["metrics"][key]
                out.append(f"| {name} | {_pct(m)} | {_ci(m)} | {m['n']} | {how} |")
        if not answers["judged"]:
            out += ["", "_LLM-judged metrics (correctness, faithfulness, relevancy) were not run: "
                    "no judge model was configured for this run._"]  # fmt: skip
        if answers["errors"]:
            out += ["", f"_{answers['errors']} question(s) failed with an infrastructure error and "
                    "are excluded._"]  # fmt: skip
    return "\n".join(out)


def update_readme(readme: Path, result: dict) -> None:
    text = readme.read_text()
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    readme.write_text(f"{before}{START}\n{render(result)}\n{END}{after}")
