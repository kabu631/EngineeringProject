"""Dev-split evidence for the two score thresholds. Never looks at the test split."""

from ..config import Settings
from .run import EvalHarness


def calibrate(settings: Settings) -> str:
    harness = EvalHarness(settings)
    retriever = harness.retriever("structure")
    scored = sorted(
        (retriever.search(c.question, 1)[0].score, c.answerable, c.id)
        for c in harness.cases
        if c.split == "dev"
    )
    rows = [f"{s:7.2f}  {'answerable' if a else 'UNANSWERABLE':12}  {i}" for s, a, i in scored]
    return "top rerank score per dev question\n" + "\n".join(rows)
