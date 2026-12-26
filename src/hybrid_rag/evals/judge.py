"""LLM-judged metrics, run with DeepEval and a Claude judge."""

import os
import threading

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

import anthropic  # noqa: E402
import pydantic  # noqa: E402
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

from ..types import Answer  # noqa: E402
from .dataset import Case  # noqa: E402

CORRECTNESS_STEPS = [
    "Compare the facts in the actual output with the expected output. The expected output is the "
    "reference; judge meaning, not wording or length.",
    "Fail the answer if it contradicts the expected output, or gets an amount, deadline, "
    "threshold or responsible party wrong.",
    "Fail the answer if it leaves out a fact the question asks for that the expected output "
    "contains.",
    "Extra detail that does not contradict the expected output is fine and must not lower the "
    "score.",
]


class JudgeError(RuntimeError):
    pass


class ClaudeJudge(DeepEvalBaseLLM):
    """DeepEval hands over a prompt and a pydantic schema; structured outputs do the rest."""

    def __init__(self, model: str, client: anthropic.Anthropic | None = None) -> None:
        self._client = client or anthropic.Anthropic(timeout=120.0, max_retries=5)
        self._lock = threading.Lock()
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        super().__init__(model)
        self.name = model

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return self.name

    def generate(self, prompt: str, schema: type[pydantic.BaseModel] | None = None):
        # The schema can very occasionally fail to be enforced; resending is the documented fix.
        for _ in range(3):
            try:
                response = self._client.messages.parse(
                    model=self.name,
                    max_tokens=16000,
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": prompt}],
                    **({"output_format": schema} if schema else {}),
                )
            except (pydantic.ValidationError, ValueError):
                continue
            with self._lock:
                self.usage["input_tokens"] += response.usage.input_tokens
                self.usage["output_tokens"] += response.usage.output_tokens
            if response.stop_reason != "end_turn":
                continue
            if schema:
                return response.parsed_output
            return next(b.text for b in response.content if b.type == "text")
        raise JudgeError("the judge returned no usable output after 3 attempts")

    async def a_generate(self, prompt: str, schema: type[pydantic.BaseModel] | None = None):
        return self.generate(prompt, schema)


class Judge:
    def __init__(self, llm: ClaudeJudge) -> None:
        self.llm = llm

    def score(self, case: Case, answer: Answer) -> dict[str, dict]:
        """Scores in [0, 1] with the judge's reason. Metric objects hold state, so they are
        created per case."""
        test_case = LLMTestCase(
            input=case.question,
            actual_output=answer.text,
            expected_output=case.expected_answer,
            retrieval_context=[f"{h.chunk.citation}\n{h.chunk.index_text}" for h in answer.hits],
        )
        metrics = {
            "faithfulness": FaithfulnessMetric(
                model=self.llm, async_mode=False, penalize_ambiguous_claims=True
            ),
            "answer_relevancy": AnswerRelevancyMetric(model=self.llm, async_mode=False),
            "correctness": GEval(
                name="Correctness",
                evaluation_steps=CORRECTNESS_STEPS,
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                model=self.llm,
                async_mode=False,
            ),
        }
        out = {}
        for name, metric in metrics.items():
            metric.measure(test_case, _show_indicator=False)
            out[name] = {"score": float(metric.score), "reason": metric.reason}
        return out
