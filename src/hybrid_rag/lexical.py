"""BM25 with a tokenizer built for legal text.

A stock tokenizer turns "§ 164.312(a)(2)(iv)" and "$51,744" into fragments that match everywhere.
This one keeps identifiers and amounts whole, and also emits each parent citation so a query for
"164.312(a)" still reaches "(a)(2)(iv)".
"""

import re

import bm25s
import numpy as np
from py_rust_stemmers import SnowballStemmer

from .types import Chunk

TOKEN_RE = re.compile(
    r"(?P<cite>\d+\.\d+[a-z]?(?:\([a-z0-9]{1,5}\))*)"
    r"|(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"|(?P<word>[a-z]+(?:'[a-z]+)?)"
)
STOPWORDS = frozenset(
    """a an and are as at be been but by can do does for from had has have how i if in into is it
    its may must no not of on or our shall should so such than that the their them then there these
    they this those to under was we were what when where which who whom will with would you
    your""".split()  # noqa: SIM905
)
_stemmer = SnowballStemmer("english")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower().replace("’", "'")):
        if cite := match.group("cite"):
            base, *_ = cite.split("(")
            tokens.append(base)
            for part in re.finditer(r"\([a-z0-9]+\)", cite):
                tokens.append(cite[: part.end()])
        elif num := match.group("num"):
            tokens.append(num.replace(",", ""))
        else:
            word = match.group("word")
            if word not in STOPWORDS:
                tokens.append(_stemmer.stem_word(word))
    return tokens


def citations(text: str) -> list[str]:
    """Section and paragraph numbers in the text, e.g. "164.312(a)(2)(iii)", lower-cased."""
    found = (m.group("cite") for m in TOKEN_RE.finditer(text.lower()))
    return list(dict.fromkeys(c for c in found if c))


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        # Paragraph citations are printed once per section in the source, so add them explicitly.
        corpus = [tokenize(f"{c.index_text}\n{' '.join(c.refs)}") for c in chunks]
        self._bm25 = bm25s.BM25(k1=1.5, b=0.75)
        self._bm25.index(corpus, show_progress=False)

    @property
    def scores(self) -> dict:
        """The precomputed scores as a sparse matrix, one column per vocabulary entry."""
        return self._bm25.scores

    @property
    def vocabulary(self) -> dict[str, int]:
        return self._bm25.vocab_dict

    def search(
        self, query: str, k: int, allowed: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        if allowed is not None:
            scores = np.where(allowed, scores, 0.0)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
