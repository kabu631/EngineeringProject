"""Export the app as static files that search in the visitor's browser, for GitHub Pages.

Python prepares everything that does not depend on the question, so demo/search.js has little to
repeat: scoring, fusion and picking passages. `score` then checks that the port, with its smaller
models, still answers the test questions."""

import io
import json
import re
import shutil
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

from .config import ROOT, Settings
from .corpus import load_documents, pdf_path, read_manifest
from .evals.dataset import load_cases
from .evals.metrics import answer_metrics, mean_ci
from .generation import MAX_QUOTED_LINES, ExtractiveGenerator, make_citation
from .index import Index
from .lexical import STOPWORDS
from .notices import Notices
from .pages import CONTEXT, page_frame, render_page, text_box
from .retrieval import MAX_NAMED, windows
from .types import Answer, Citation, Hit, Segment

HUB = "https://huggingface.co/Xenova/{}/resolve/{}/{}"
EMBED = ("bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3")
RERANK = ("ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec")
# Eight-bit versions of the models the server uses: 57 MB in place of 157 MB.
MODELS = {
    "embed.onnx": (
        HUB.format(*EMBED, "onnx/model_quantized.onnx"),
        "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    ),
    "rerank.onnx": (
        HUB.format(*RERANK, "onnx/model_quantized.onnx"),
        "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe",
    ),
    "tokenizer.json": (
        HUB.format(*EMBED, "tokenizer.json"),
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
}
RUNTIME = {
    "ort.mjs": "onnxruntime-web/dist/ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs": "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm": "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
    "tokenizers.mjs": "@huggingface/tokenizers/dist/tokenizers.min.mjs",
}
PAGE_DPI = 150


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def _models(cache: Path) -> Iterator[Path]:
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in MODELS.items():
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=300) as response:
                path.write_bytes(response.read())
        found = sha256(path.read_bytes()).hexdigest()
        if found != digest:
            path.unlink()
            raise RuntimeError(f"{url}: sha256 {found} is not the expected {digest}")
        yield path


def _page(pdf: Path, page: int, text: tuple, out: Path) -> None:
    from PIL import Image

    png = render_page(pdf, page, (), text, False, PAGE_DPI)
    Image.open(io.BytesIO(png)).convert("L").save(out, "WEBP", quality=60, method=4)


def _search_data(index: Index, settings: Settings, notices: Notices) -> dict:
    generator = ExtractiveGenerator(index, None, settings.extractive_min_score)
    known: dict = {}

    def citation(c: Citation) -> dict:
        found = [known.setdefault(n, len(known)) for n in
                 notices.for_citations(index.documents, [c])]  # fmt: skip
        return asdict(c) | ({"notices": found} if found else {})

    chunks = []
    for chunk in index.chunks:
        doc = index.documents[chunk.doc_id]
        chunks.append({
            "doc_id": chunk.doc_id,
            "citation": chunk.citation,
            "heading": chunk.heading,
            "windows": windows(chunk, settings.rerank_window_chars),
            "paragraphs": [citation(make_citation(doc, chunk.citation, a, b))
                           for _, a, b in generator._candidates(Hit(chunk, 0.0))],
        })  # fmt: skip
    cited = {}
    for doc in index.documents.values():
        cited[doc.doc_id] = {
            number: citation(make_citation(doc, *span))
            for number, span in index.cited_spans(doc.doc_id).items()
            if span[2] - span[1] <= MAX_QUOTED_LINES
        }
    scores = index.bm25.scores
    return {
        "settings": {
            "candidates": settings.candidates, "top_k": settings.top_k, "rrf_k": settings.rrf_k,
            "min_rerank_score": settings.min_rerank_score, "max_named": MAX_NAMED,
            "extractive_min_score": settings.extractive_min_score,
            "passages": generator._passages,
        },
        "chunks": chunks,
        "cited": cited,
        "named": index.by_citation,
        "notices": [asdict(n) for n in known],
        "bm25": {"vocabulary": index.bm25.vocabulary, "offsets": scores["indptr"].tolist(),
                 "stopwords": sorted(STOPWORDS)},
    }  # fmt: skip


def export(settings: Settings, out: Path, pipeline) -> None:
    """Write the whole site. `npm ci` in demo/ must have run."""
    if (out / "index.html").exists():
        shutil.rmtree(out)
    elif out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not empty and does not look like an earlier export")
    index, notices = pipeline.index, pipeline.notices
    data = out / "data"

    _write(data / "search.json", _search_data(index, settings, notices))
    index.vectors.astype("<f4").tofile(data / "vectors.bin")
    scores = index.bm25.scores
    scores["indices"].astype("<u2").tofile(data / "bm25-chunks.bin")
    scores["data"].astype("<f4").tofile(data / "bm25-scores.bin")
    shutil.copy(settings.evals_dir / "results" / "latest.json", data / "evals.json")

    editions = {e["doc_id"]: e["edition"] for e in read_manifest(settings.corpus_dir)}
    documents, jobs = [], []
    for doc in index.documents.values():
        pages = {ln.page for ln in doc.lines}
        documents.append({"doc_id": doc.doc_id, "citation": doc.citation, "title": doc.title,
                          "url": doc.url, "edition": editions[doc.doc_id],
                          "pages": max(pages)})  # fmt: skip
        pdf = pdf_path(settings.corpus_dir, doc.doc_id)
        folder = data / doc.doc_id
        folder.mkdir()
        frames = {}
        for page in sorted(pages):
            text = text_box(doc, page)
            frames[page] = page_frame(pdf, page, text)
            jobs.append((pdf, page, text, folder / f"{page}.webp"))
        _write(folder / "lines.json", {
            "frames": frames, "context": CONTEXT,
            "lines": [[ln.page, ln.line, ln.text, *(round(v, 1) for v in ln.bbox)]
                      for ln in doc.lines],
        })  # fmt: skip
    _write(data / "documents.json", documents)
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        list(pool.map(_page, *zip(*jobs, strict=True), chunksize=8))

    html = (Path(__file__).parent / "static" / "index.html").read_text()
    # The example questions are the first thing people click, so their answers are saved ahead.
    from .api import _answer

    examples = json.loads(re.search(r'id="examples-data">(.*?)</script>', html, re.S).group(1))
    _write(data / "saved.json", {q: _answer(pipeline.ask(q)) for q in examples})

    (out / "index.html").write_text(
        html.replace("<!-- demo -->", '<script src="backend.js"></script>')
    )
    source = ROOT / "demo"
    for name in ("THIRD_PARTY.md", "backend.js", "batches.js", "encoder.js", "search.js"):
        shutil.copy(source / name, out / name)
    for name, path in RUNTIME.items():
        (out / "lib").mkdir(exist_ok=True)
        shutil.copy(source / "node_modules" / path, out / "lib" / name)
    # The stemmer is a CommonJS file; give it an `exports` to fill and pass that on.
    stemmer = (source / "node_modules/snowball-stemmers/snowball-stemmers.js").read_text()
    (out / "lib" / "stemmer.mjs").write_text(
        f"const exports = {{}};\n{stemmer}\nexport default exports;\n"
    )
    for path in _models(settings.model_cache_dir / "demo"):
        (out / "models").mkdir(exist_ok=True)
        shutil.copy(path, out / "models" / path.name)
    (out / ".nojekyll").touch()
    _write(data / "downloads.json", {
        str(p.relative_to(out)): p.stat().st_size
        for p in [*out.glob("lib/*.wasm"), *out.glob("models/*"), *data.glob("*.bin"),
                  data / "search.json"]
    })  # fmt: skip


def score(settings: Settings, answers: Path, site: Path) -> dict:
    """Score the answers demo/check.mjs wrote, and put the result on the site's scoreboard."""
    documents = {d.doc_id: d for d in load_documents(settings.corpus_dir)}
    cases = {c.id: c for c in load_cases(settings.evals_dir / "dataset.jsonl", documents)}
    published = json.loads((settings.evals_dir / "results" / "latest.json").read_text())
    served = {c["id"]: c["answer"] for c in published["answers"]["cases"]}
    rows = [json.loads(line) for line in answers.read_text().splitlines()]
    if {r["id"] for r in rows} != set(served):
        raise RuntimeError("the answers do not cover the test split")
    metrics: dict[str, list[float]] = {"key_facts": [], "cites_evidence": [], "answered": [],
                                       "correct_abstention": []}  # fmt: skip
    for row in rows:
        a, case = row["answer"], cases[row["id"]]
        segments = [
            Segment(s["text"], [
                Citation(**{k: v for k, v in c.items() if k != "notices"}) for c in s["citations"]
            ])
            for s in a["segments"]
        ]  # fmt: skip
        m = answer_metrics(Answer(case.question, segments, a["abstained"], a["abstain_reason"],
                                  "extractive", []), case)  # fmt: skip
        if case.answerable:
            metrics["key_facts"].append(m["key_facts"])
            metrics["cites_evidence"].append(m["cites_evidence"])
            metrics["answered"].append(1 - m["abstained"])
        else:
            metrics["correct_abstention"].append(m["abstained"])
    result = {
        "n": len(rows),
        "same_answer": sum(r["answer"]["answer"] == served[r["id"]] for r in rows),
        "metrics": {k: mean_ci(v) for k, v in metrics.items()},
    }
    path = site / "data" / "evals.json"
    _write(path, json.loads(path.read_text()) | {"demo": result})
    return result
