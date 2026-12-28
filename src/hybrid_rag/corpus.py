"""Fetch the source PDFs and parse them into Documents."""

import hashlib
import json
import logging
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from .parsing import parse_pdf
from .types import Document

log = logging.getLogger(__name__)


def read_manifest(corpus_dir: Path) -> list[dict]:
    return json.loads((corpus_dir / "manifest.json").read_text())["documents"]


def pdf_path(corpus_dir: Path, doc_id: str) -> Path:
    return corpus_dir / "pdfs" / f"{doc_id}.pdf"


def fetch(corpus_dir: Path) -> None:
    """Download any PDF that is missing and check every file against the manifest."""
    for entry in read_manifest(corpus_dir):
        path = pdf_path(corpus_dir, entry["doc_id"])
        if not path.exists():
            log.info("downloading %s", entry["url"])
            path.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(entry["url"], headers={"User-Agent": "hybrid-rag"})
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"{path.name}: sha256 {digest} does not match the manifest")


@lru_cache(maxsize=1)
def load_documents(corpus_dir: Path) -> list[Document]:
    entries = read_manifest(corpus_dir)
    # Spawn, not fork: the parent may already hold ONNX runtime threads.
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        parsed = pool.map(
            parse_pdf,
            [pdf_path(corpus_dir, e["doc_id"]) for e in entries],
            [e["part"] for e in entries],
        )
        parsed = list(parsed)
    documents = []
    for entry, lines in zip(entries, parsed, strict=True):
        log.info("%s: %d lines", entry["doc_id"], len(lines))
        documents.append(
            Document(entry["doc_id"], entry["citation"], entry["title"], entry["url"], lines)
        )
    return documents
