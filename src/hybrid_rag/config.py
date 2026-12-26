"""All tunables in one place. Every field can be overridden with a RAG_* environment variable."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    corpus_dir: Path = ROOT / "corpus"
    index_dir: Path = ROOT / "data" / "index"
    evals_dir: Path = ROOT / "evals"
    model_cache_dir: Path = ROOT / "data" / "models"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    chunker: Literal["structure", "fixed"] = "structure"
    chunk_max_chars: int = 1500

    # Each retriever contributes `candidates` chunks; the fused top `candidates` are reranked
    # and the best `top_k` reach the generator.
    candidates: int = 20
    top_k: int = 6
    rrf_k: int = 60
    # The reranker reads chunks in passages of this size and keeps the best passage's score.
    rerank_window_chars: int = 400

    # Below this reranker logit nothing relevant was retrieved and the LLM is never called. On the
    # dev split, answerable questions worded unlike the text score as low as -9.7 and plausible
    # unanswerable ones as high as 0.9 (`hybrid-rag calibrate`), so the score cannot tell those
    # apart. This gate only stops off-topic questions (about -11); the LLM judges the rest.
    min_rerank_score: float = -10.5
    # The no-LLM extractive generator has nothing else to stop it, so its bar is higher: the best
    # balance of wrong answers and wrong refusals on the dev split.
    extractive_min_score: float = -2.0

    # "auto" uses Claude when a model and credentials are configured, else the extractive fallback.
    generator: Literal["auto", "claude", "extractive"] = "auto"
    answer_model: str | None = None
    answer_effort: Literal["low", "medium", "high"] = "medium"
    judge_model: str | None = None

    max_question_chars: int = 1000
    # Questions and searches per client IP; 0 turns the limit off.
    rate_limit_per_minute: int = 30
    # Reader feedback is appended here, one JSON object per line.
    feedback_path: Path = ROOT / "data" / "feedback.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
