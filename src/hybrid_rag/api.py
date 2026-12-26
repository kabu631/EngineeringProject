"""HTTP API and the single-page UI."""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import anthropic
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, StringConstraints

from .config import Settings, get_settings
from .corpus import pdf_path
from .generation import GenerationTruncated
from .pages import render_page
from .pipeline import Pipeline
from .retrieval import Mode
from .types import Answer, Hit

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3)]


class AskRequest(BaseModel):
    question: Question


class SearchRequest(BaseModel):
    query: Question
    k: Annotated[int, Query(ge=1, le=20)] = 6
    mode: Mode = "hybrid_rerank"


def _hit(hit: Hit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk.chunk_id,
        "doc_id": hit.chunk.doc_id,
        "citation": hit.chunk.citation,
        "heading": hit.chunk.heading,
        "text": hit.chunk.text,
        "start": hit.chunk.start,
        "end": hit.chunk.end,
        "score": round(hit.score, 4),
        "bm25_rank": hit.bm25_rank,
        "vector_rank": hit.vector_rank,
    }


def _answer(answer: Answer) -> dict[str, Any]:
    return {
        "question": answer.question,
        "answer": answer.text,
        "abstained": answer.abstained,
        "abstain_reason": answer.abstain_reason,
        "generator": answer.generator,
        "segments": [asdict(s) for s in answer.segments],
        "citations": [asdict(c) for c in answer.citations],
        "retrieved": [_hit(h) for h in answer.hits],
        "warnings": answer.warnings,
        "timings_ms": answer.timings_ms,
        "usage": answer.usage,
    }


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load before accepting traffic, so a bad index stops the deploy and not a request.
        app.state.pipeline = pipeline or Pipeline.from_settings(settings)
        log.info("ready: %d chunks, generator=%s", len(app.state.pipeline.index.chunks),
                 app.state.pipeline.generator.name)  # fmt: skip
        yield

    app = FastAPI(title="Hybrid RAG over US federal regulations", lifespan=lifespan)

    @app.middleware("http")
    async def request_log(request: Request, call_next) -> Response:
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        log.info("%s %s %s -> %d in %.0f ms", request_id, request.method, request.url.path,
                 response.status_code, (time.perf_counter() - started) * 1000)  # fmt: skip
        return response

    @app.exception_handler(anthropic.APIError)
    def upstream_error(request: Request, error: anthropic.APIError) -> JSONResponse:
        log.error("generation failed: %s", error)
        if isinstance(error, anthropic.RateLimitError):
            return JSONResponse({"detail": "The language model is busy. Try again shortly."}, 503)
        return JSONResponse({"detail": "The language model request failed."}, 502)

    @app.exception_handler(GenerationTruncated)
    def truncated(request: Request, error: GenerationTruncated) -> JSONResponse:
        return JSONResponse({"detail": "The answer was cut off, so it was discarded."}, 502)

    def check_length(text: str) -> str:
        if len(text) > settings.max_question_chars:
            raise HTTPException(
                422, f"Questions are limited to {settings.max_question_chars} characters."
            )
        return text

    def document(doc_id: str):
        doc = app.state.pipeline.index.documents.get(doc_id)
        if doc is None:
            raise HTTPException(404, f"No document {doc_id!r}.")
        return doc

    # Handlers are plain functions: the work is CPU-bound or blocking I/O, so FastAPI runs it in
    # its thread pool.

    @app.post("/api/ask")
    def ask(body: AskRequest) -> dict[str, Any]:
        return _answer(app.state.pipeline.ask(check_length(body.question)))

    @app.post("/api/search")
    def search(body: SearchRequest) -> dict[str, Any]:
        hits = app.state.pipeline.retriever.search(check_length(body.query), body.k, body.mode)
        return {"query": body.query, "mode": body.mode, "hits": [_hit(h) for h in hits]}

    @app.get("/api/documents")
    def documents() -> list[dict[str, Any]]:
        return [
            {"doc_id": d.doc_id, "citation": d.citation, "title": d.title, "url": d.url,
             "pages": max(line.page for line in d.lines)}
            for d in app.state.pipeline.index.documents.values()
        ]  # fmt: skip

    @app.get("/api/documents/{doc_id}/lines")
    def lines(
        doc_id: str,
        start: Annotated[int, Query(ge=0)],
        end: Annotated[int, Query(ge=1)],
        context: Annotated[int, Query(ge=0, le=20)] = 3,
    ) -> dict[str, Any]:
        """The cited lines with their page and line numbers, plus a little context."""
        doc = document(doc_id)
        if not start < end <= len(doc.lines) or end - start > 200:
            raise HTTPException(422, "Invalid line range.")
        low, high = max(0, start - context), min(len(doc.lines), end + context)
        return {
            "citation": doc.citation,
            "title": doc.title,
            "url": f"{doc.url}#page={doc.lines[start].page}",
            "lines": [
                {"page": ln.page, "line": ln.line, "text": ln.text, "cited": start <= i < end}
                for i, ln in enumerate(doc.lines[low:high], start=low)
            ],
        }

    @app.get("/api/documents/{doc_id}/pages/{page}.png")
    def page_image(
        doc_id: str,
        page: int,
        start: Annotated[int, Query(ge=0)] = 0,
        end: Annotated[int, Query(ge=0)] = 0,
    ) -> Response:
        """The original PDF page with lines[start:end] highlighted."""
        doc = document(doc_id)
        if not 1 <= page <= max(line.page for line in doc.lines):
            raise HTTPException(404, f"{doc.citation} has no page {page}.")
        boxes = tuple(ln.bbox for ln in doc.lines[start:end] if ln.page == page)
        png = render_page(pdf_path(settings.corpus_dir, doc_id), page, boxes)
        return Response(png, media_type="image/png", headers={"cache-control": "max-age=3600"})

    @app.get("/api/evals")
    def evals() -> dict[str, Any]:
        try:
            return json.loads((settings.evals_dir / "results" / "latest.json").read_text())
        except FileNotFoundError:
            raise HTTPException(404, "No eval results yet. Run `hybrid-rag eval`.") from None

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        p = app.state.pipeline
        return {"status": "ok", "chunks": len(p.index.chunks), "generator": p.generator.name}

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
