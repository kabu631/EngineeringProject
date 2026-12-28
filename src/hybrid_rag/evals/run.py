"""Run the evals and write evals/results/latest.json, the one source for every scoreboard."""

import json
import logging
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from ..config import Settings
from ..encoders import CrossEncoderReranker, FastEmbedder
from ..index import StaleIndexError, build_index, load_index
from ..pipeline import Pipeline, make_generator
from ..retrieval import MODES, Retriever
from .dataset import CATEGORIES, Case, load_cases
from .metrics import answer_metrics, mean_ci, retrieval_metrics

log = logging.getLogger(__name__)

RETRIEVAL_METRICS = ("recall_at_k", "hit_at_1", "mrr", "ndcg")


class EvalHarness:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = FastEmbedder(settings)
        self.reranker = CrossEncoderReranker(settings)
        self._retrievers: dict[str, Retriever] = {}
        documents = self.retriever("structure").index.documents
        self.cases = load_cases(settings.evals_dir / "dataset.jsonl", documents)

    def retriever(self, chunker: str) -> Retriever:
        if chunker not in self._retrievers:
            settings = self.settings.model_copy(update={"chunker": chunker})
            try:
                index = load_index(settings)
            except StaleIndexError:
                index = build_index(settings, self.embedder)
            self._retrievers[chunker] = Retriever(
                index,
                self.embedder,
                self.reranker,
                candidates=settings.candidates,
                rrf_k=settings.rrf_k,
                window_chars=settings.rerank_window_chars,
            )
        return self._retrievers[chunker]

    # --- retrieval --------------------------------------------------------------------------

    def retrieval(self, split: str) -> dict:
        """The ablation: every retrieval mode, plus the full pipeline on fixed-size chunks."""
        cases = [c for c in self.cases if c.split == split and c.answerable]
        k = self.settings.top_k
        configs = [("structure", mode) for mode in MODES] + [("fixed", "hybrid_rerank")]
        rows, by_category, misses = [], {}, {}
        for chunker, mode in configs:
            retriever = self.retriever(chunker)
            scores, latencies = [], []
            per_category: dict[str, list[float]] = defaultdict(list)
            missed = []
            for case in cases:
                started = time.perf_counter()
                # Rank the whole pool so MRR and nDCG see past k; recall is cut at k.
                hits = retriever.search(case.question, self.settings.candidates, mode)
                latencies.append((time.perf_counter() - started) * 1000)
                m = retrieval_metrics(hits, case, k)
                scores.append(m)
                per_category[case.category].append(m["recall_at_k"])
                if m["recall_at_k"] < 1:
                    missed.append(case.id)
            name = f"{chunker}/{mode}"
            rows.append(
                {
                    "chunker": chunker,
                    "mode": mode,
                    "metrics": {m: mean_ci([s[m] for s in scores]) for m in RETRIEVAL_METRICS},
                    "latency_ms_p50": sorted(latencies)[len(latencies) // 2],
                }
            )
            by_category[name] = {c: mean_ci(v) for c, v in per_category.items()}
            misses[name] = missed
        return {"k": k, "n": len(cases), "rows": rows, "recall_by_category": by_category,
                "misses": misses}  # fmt: skip

    # --- answers ----------------------------------------------------------------------------

    def answers(self, split: str, judge, workers: int, run_dir: Path) -> dict:
        cases = [c for c in self.cases if c.split == split]
        retriever = self.retriever("structure")
        generator = make_generator(self.settings, retriever.index, self.reranker)
        pipeline = Pipeline(self.settings, retriever, generator)

        def run(case: Case) -> dict:
            row: dict = {"case": case.id, "category": case.category, "question": case.question}
            try:
                answer = pipeline.ask(case.question)
                row |= {
                    "answer": answer.text,
                    "abstain_reason": answer.abstain_reason,
                    "citations": [asdict(c) for c in answer.citations],
                    "retrieved": [h.chunk.citation for h in answer.hits],
                    "warnings": answer.warnings,
                    "timings_ms": answer.timings_ms,
                    "usage": answer.usage,
                    "metrics": answer_metrics(answer, case),
                }
                if judge and case.answerable and not answer.abstained:
                    row["judge"] = judge.score(case, answer)
            except Exception as error:  # an outage must not be scored as a wrong answer
                log.exception("case %s failed", case.id)
                row["error"] = f"{type(error).__name__}: {error}"
            return row

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(run, cases))
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / f"answers-{split}.jsonl").open("w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        return summarise_answers(rows, {c.id: c for c in cases}, generator.name, judge)


def _published(row: dict, case: Case) -> dict:
    metrics = row.get("metrics", {})
    if "error" in row:
        outcome = "error"
    elif case.answerable:
        outcome = "pass" if metrics["key_facts"] and metrics["cites_evidence"] else "fail"
    else:
        outcome = "pass" if metrics["abstained"] else "fail"
    return {
        "id": case.id,
        "category": CATEGORIES[case.category],
        "question": case.question,
        "expected": case.expected_answer,
        "answer": row.get("answer", ""),
        "cited": list(dict.fromkeys(c["citation"] for c in row.get("citations", []))),
        "outcome": outcome,
    }


def summarise_answers(rows: list[dict], cases: dict[str, Case], generator: str, judge) -> dict:
    scored = [r for r in rows if "error" not in r]
    answerable = [r for r in scored if cases[r["case"]].answerable]
    unanswerable = [r for r in scored if not cases[r["case"]].answerable]

    def rate(group: list[dict], metric: str) -> dict:
        return mean_ci([r["metrics"][metric] for r in group])

    metrics = {
        "key_facts": rate(answerable, "key_facts"),
        "cites_evidence": rate(answerable, "cites_evidence"),
        "answered": mean_ci([1 - r["metrics"]["abstained"] for r in answerable]),
        "correct_abstention": rate(unanswerable, "abstained"),
    }
    judged = [r for r in answerable if "judge" in r]
    if judge:
        for name in ("faithfulness", "answer_relevancy"):
            metrics[name] = mean_ci([r["judge"][name]["score"] for r in judged])
        # An "I don't know" to an answerable question is a wrong answer.
        metrics["correctness"] = mean_ci(
            [r["judge"]["correctness"]["score"] if "judge" in r else 0.0 for r in answerable]
        )
    totals = sorted(r["timings_ms"]["total"] for r in scored)
    usage: Counter = Counter()
    for r in scored:
        usage.update(r["usage"])
    return {
        "generator": generator,
        "judged": bool(judge),
        "n": len(rows),
        "errors": len(rows) - len(scored),
        "metrics": metrics,
        # Every question with its outcome, so readers can judge the failures for themselves.
        "cases": [_published(r, cases[r["case"]]) for r in rows],
        "latency_ms_p50": totals[len(totals) // 2] if totals else None,
        "usage": dict(usage),
        "judge_usage": dict(judge.llm.usage) if judge else {},
    }


def make_judge(settings: Settings):
    if not settings.judge_model:
        return None
    from .judge import ClaudeJudge, Judge

    return Judge(ClaudeJudge(settings.judge_model))


def run_evals(settings: Settings, *, split: str = "test", answers: bool = True,
              judge: bool = True, workers: int = 4) -> dict:  # fmt: skip
    harness = EvalHarness(settings)
    started = datetime.now(UTC)
    run_dir = settings.evals_dir / "runs" / started.strftime("%Y%m%dT%H%M%SZ")
    index = harness.retriever("structure").index
    result = {
        "generated_at": started.isoformat(timespec="seconds"),
        "split": split,
        "corpus": {
            "documents": len(index.documents),
            "pages": sum(max(ln.page for ln in d.lines) for d in index.documents.values()),
            "chunks": len(index.chunks),
        },
        "dataset": {
            "total": len(harness.cases),
            "splits": dict(Counter(c.split for c in harness.cases)),
            "categories": {
                name: sum(c.category == key and c.split == split for c in harness.cases)
                for key, name in CATEGORIES.items()
            },
        },
        "models": {"embedding": settings.embed_model, "reranker": settings.rerank_model},
        "retrieval": harness.retrieval(split),
    }
    if answers:
        active = make_judge(settings) if judge else None
        result["answers"] = harness.answers(split, active, workers, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_thresholds(result: dict, path: Path) -> list[str]:
    """Regressions against evals/thresholds.json, as readable messages."""
    serving = next(
        r for r in result["retrieval"]["rows"]
        if (r["chunker"], r["mode"]) == ("structure", "hybrid_rerank")
    )  # fmt: skip
    return below_floors({
        "retrieval": serving["metrics"], "answers": result.get("answers", {}).get("metrics"),
    }, path)  # fmt: skip


def below_floors(actual: dict, path: Path) -> list[str]:
    failures = []
    wanted = json.loads(path.read_text())
    for group, limits in wanted.items():
        if actual.get(group) is None:
            continue
        for metric, minimum in limits.items():
            value = actual[group].get(metric, {}).get("mean")
            if value is not None and value < minimum:
                failures.append(f"{group}.{metric} = {value:.3f}, below the floor of {minimum}")
    return failures
