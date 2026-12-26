"""Question in, grounded answer or "I don't know" out."""

import logging
import time
from collections.abc import Collection

from .config import Settings
from .encoders import CrossEncoderReranker, FastEmbedder
from .generation import (
    ABSTAIN_PREFIX,
    ClaudeGenerator,
    ExtractiveGenerator,
    GenerationRefused,
    Generator,
    unsupported_numbers,
)
from .index import Index, load_index
from .notices import Notices
from .retrieval import Retriever
from .types import Answer, Segment

log = logging.getLogger(__name__)


class ConfigurationError(RuntimeError):
    pass


def _has_anthropic_credentials() -> bool:
    import anthropic

    try:
        client = anthropic.Anthropic()
    except anthropic.AnthropicError:
        return False
    return bool(client.api_key or client.auth_token or getattr(client, "credentials", None))


def make_generator(settings: Settings, index: Index, reranker) -> Generator:
    kind = settings.generator
    if kind == "auto":
        ready = settings.answer_model and _has_anthropic_credentials()
        kind = "claude" if ready else "extractive"
    if kind == "claude":
        if not settings.answer_model:
            raise ConfigurationError(
                "RAG_GENERATOR=claude needs RAG_ANSWER_MODEL set to a Claude model ID "
                "(https://platform.claude.com/docs/en/about-claude/models/overview)"
            )
        return ClaudeGenerator(index, settings.answer_model, settings.answer_effort)
    return ExtractiveGenerator(index, reranker, settings.extractive_min_score)


def _abstain(text: str) -> list[Segment]:
    return [Segment(f"{ABSTAIN_PREFIX}. {text}")]


class Pipeline:
    def __init__(self, settings: Settings, retriever: Retriever, generator: Generator) -> None:
        self.settings = settings
        self.retriever = retriever
        self.generator = generator
        self.notices = Notices.from_manifest(settings.corpus_dir)

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pipeline":
        index = load_index(settings)
        reranker = CrossEncoderReranker(settings)
        retriever = Retriever(
            index,
            FastEmbedder(settings),
            reranker,
            candidates=settings.candidates,
            rrf_k=settings.rrf_k,
            window_chars=settings.rerank_window_chars,
        )
        return cls(settings, retriever, make_generator(settings, index, reranker))

    @property
    def index(self) -> Index:
        return self.retriever.index

    def ask(self, question: str, doc_ids: Collection[str] | None = None) -> Answer:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        hits = self.retriever.search(
            question, self.settings.top_k, timings=timings, doc_ids=doc_ids
        )

        def finish(segments, reason=None, usage=None, warnings=()) -> Answer:
            timings["total"] = (time.perf_counter() - started) * 1000
            answer = Answer(
                question=question,
                segments=segments,
                abstained=reason is not None,
                abstain_reason=reason,
                generator=self.generator.name,
                hits=hits,
                warnings=list(warnings),
                timings_ms={k: round(v, 1) for k, v in timings.items()},
                usage=usage or {},
            )
            answer.notices = self.notices.for_citations(self.index.documents, answer.citations)
            return answer

        # Gate 1: nothing relevant was retrieved, so there is nothing to ground an answer in.
        if not hits or not (hits[0].named or hits[0].score >= self.settings.min_rerank_score):
            scope = "selected" if doc_ids else "indexed"
            message = f"Nothing in the {scope} regulations matches this question."
            return finish(_abstain(message), "no_evidence")

        t = time.perf_counter()
        try:
            segments, usage = self.generator.generate(question, hits)
        except GenerationRefused as refusal:
            log.warning("generation refused, request %s", refusal)
            return finish(_abstain("The model declined to answer this question."), "refusal")
        timings["generate"] = (time.perf_counter() - t) * 1000

        text = "".join(s.text for s in segments).strip()
        # Gate 2: the generator found the evidence insufficient.
        if text.replace("’", "'").startswith(ABSTAIN_PREFIX):
            return finish(segments, "model_abstained", usage)
        # Gate 3: an answer that cites nothing is not grounded, however plausible it reads.
        if not any(s.citations for s in segments):
            log.warning("withheld an uncited answer to %r", question)
            return finish(_abstain("No source line supports an answer to this question."),
                          "uncited", usage)  # fmt: skip

        warnings = [
            f"The figure {n} does not appear in the retrieved text."
            for n in unsupported_numbers(text, hits, (c for s in segments for c in s.citations))
        ]
        return finish(segments, None, usage, warnings)
