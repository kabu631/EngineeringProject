# Hybrid RAG assistant for federal regulations

Ask a question about nine US federal regulations (HIPAA, the FTC privacy and telemarketing rules,
overtime, FMLA, OSHA recordkeeping). The answer cites the exact page and lines of the official PDF,
or says "I don't know". Search combines BM25 with vectors and reranks the result, and every part of
that is measured on hand-labelled questions.

**[Try the live demo](https://kabu631.github.io/hybrid-rag-assistant/)**. It runs the same search in your
browser, with no server or API key, so it quotes the regulation and does not write answers.

## Eval scoreboard

<!-- scoreboard:start -->
_75 hand-labelled questions, scored on the 48 in the held-out `test` split · 9 regulations, 272 PDF pages, 1084 chunks · run 2026-12-26_

**Retrieval** (38 answerable questions)

| Configuration | Recall@6 (95% CI) | Hit@1 | MRR | nDCG@20 | p50 latency |
|---|---:|---:|---:|---:|---:|
| BM25 only | 76% (63–89) | 47% | 0.59 | 0.64 | <1 ms |
| Vector only | 76% (63–89) | 50% | 0.60 | 0.66 | 9 ms |
| Hybrid (RRF) | 82% (68–92) | 50% | 0.64 | 0.72 | 11 ms |
| **Hybrid + rerank (serving)** | 87% (76–97) | 63% | 0.74 | 0.79 | 842 ms |
| Hybrid + rerank, fixed-size chunks | 76% (63–89) | 50% | 0.63 | 0.69 | 850 ms |

Recall@6 by question type:

| Question type | n | BM25 | Vector | Hybrid + rerank |
|---|---:|---:|---:|---:|
| Exact citation or term | 5 | 100% | 80% | 100% |
| Amounts and deadlines | 8 | 100% | 88% | 88% |
| Plain-language paraphrase | 8 | 62% | 75% | 75% |
| Table lookup | 5 | 80% | 60% | 80% |
| Look-alike rules | 8 | 62% | 62% | 88% |
| Two pieces of evidence | 4 | 50% | 100% | 100% |

**Answers** (extractive fallback, no LLM: quotes the best passages verbatim)

| Metric | Score | 95% CI | n | How it is measured |
|---|---:|---:|---:|---|
| Key facts present | 58% | 42–74 | 38 | every required amount, date or term is in the answer |
| Cites the right lines | 63% | 47–79 | 38 | a citation overlaps the gold lines |
| Answered when it should | 87% | 76–97 | 38 | answerable questions not refused |
| Says “I don't know” when it should | 30% | 0–60 | 10 | unanswerable questions |

_LLM-judged metrics (correctness, faithfulness, relevancy) were not run: no judge model was configured for this run._
<!-- scoreboard:end -->

![The assistant with the eval scoreboard on the right](docs/screenshot.png)

## Run it

Needs Python 3.11 or newer. The first `index` downloads about 150 MB of model weights and takes a
minute or two on a laptop CPU.

```sh
pip install -e ".[eval,dev]"
hybrid-rag index
hybrid-rag serve            # http://127.0.0.1:8000, API docs at /docs
```

That works without an API key, using a fallback that quotes the closest passages and writes nothing
itself. For real answers, let it use Claude:

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export RAG_ANSWER_MODEL=...   # a current Claude model ID
hybrid-rag ask "How long do we have to report an amputation to OSHA?"
```

Or with Docker, which bakes the weights and the index into the image:

```sh
docker build -t hybrid-rag .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY -e RAG_ANSWER_MODEL hybrid-rag
```

## How it works

| Step | What happens | Code |
|---|---|---|
| Parse | Two-column PDFs become lines in reading order, each with its page, line number and position. Tables keep their rows, merged cells and column titles, including across pages. | [`parsing.py`](src/hybrid_rag/parsing.py) |
| Chunk | Chunks follow sections and paragraphs, never cut across a section, and carry a computed citation such as `45 CFR § 164.312(a)`. | [`chunking.py`](src/hybrid_rag/chunking.py) |
| Retrieve | BM25, with a tokenizer that keeps `164.312(a)(2)` and `$22,626` whole, plus `bge-small-en-v1.5` vectors. Their top 20s are merged with reciprocal rank fusion. | [`lexical.py`](src/hybrid_rag/lexical.py), [`retrieval.py`](src/hybrid_rag/retrieval.py) |
| Rerank | A MiniLM cross-encoder scores the top 20 in 400-character windows; a chunk scores as its best window. A paragraph the question cites by number always goes first. | [`retrieval.py`](src/hybrid_rag/retrieval.py) |
| Answer | Claude gets the top 6 chunks as documents with one block per printed line, so the API's citations point at exact lines. | [`generation.py`](src/hybrid_rag/generation.py) |
| Check | The answer is withheld if nothing relevant was found, if the model finds the evidence insufficient, or if it cites nothing. Figures that are not in the sources are flagged. | [`pipeline.py`](src/hybrid_rag/pipeline.py) |
| Warn | A citation to text that is printed but struck down or superseded gets a dated notice with a source. | [`notices.py`](src/hybrid_rag/notices.py) |

On the page you can limit the search to one regulation, see each citation highlighted in the printed
PDF, copy an answer with its citations, share a link to a question, and open every eval question with
its answer, misses first.

The API is small: `POST /api/ask`, `POST /api/search` (both take `doc_ids` to limit the search),
`POST /api/feedback`, `GET /api/evals`, and `GET /api/documents/{id}/pages/{n}.png`, which returns the
printed page with the cited lines highlighted.

## The demo

[`demo/`](demo) ports the search and ranking to JavaScript. `hybrid-rag export-demo` precomputes
everything that does not depend on the question and writes a static site; the browser runs 8-bit
versions of the same two models in web workers. The site is rebuilt and deployed to GitHub Pages on
every push to `main`, after the port has answered all 48 test questions and stayed above the score
floors.

```sh
(cd demo && npm ci --ignore-scripts)
hybrid-rag export-demo site
node demo/check.mjs site answers.jsonl && hybrid-rag score-demo answers.jsonl site
python -m http.server --directory site
```

With the full-size models the port gives the server's answer to all 48 questions, word for word. With
the smaller models it gives the same answer to 40, and scores the same on every answer metric.

## Running it for other people

- **Sign-in is not included.** Put the app behind your own login or proxy before it leaves your
  network: every question costs money once Claude is on.
- **Rate limit:** 30 requests a minute per client IP (`RAG_RATE_LIMIT_PER_MINUTE`), counted per server
  process. Behind a proxy, set `FORWARDED_ALLOW_IPS` to the proxy's address, or all visitors share one
  limit.
- **Feedback** goes to `data/feedback.jsonl` (`RAG_FEEDBACK_PATH`) with the question and answer text.
  In Docker, point it at a mounted volume to keep it. Answers marked unhelpful are good candidates for
  new eval questions.

## How it is evaluated

[`evals/dataset.jsonl`](evals/dataset.jsonl) holds 75 questions: exact citations, amounts and
deadlines, plain-language rewordings, table lookups, rules that are easy to confuse, questions that
need two passages, and questions the documents cannot answer.

- **Gold evidence is a verbatim quote, not a chunk ID.** The same labels can score any chunker, which
  is how the fixed-size baseline is compared.
- **Tuning and reporting are separate.** Thresholds and the reranking window were chosen on the 27
  `dev` questions. The scoreboard uses only the 48 `test` questions.
- **Two kinds of answer metric.** Key facts, citations and refusals are checked by code. Correctness,
  faithfulness and relevancy use [DeepEval](https://github.com/confident-ai/deepeval) with Claude as
  the judge.
- **Failed API calls are reported as errors**, not scored as wrong answers.

```sh
hybrid-rag eval --no-judge              # free: retrieval, key facts, citations, refusals
export RAG_JUDGE_MODEL=...              # a Claude model ID, ideally not the answering one
hybrid-rag eval --publish               # everything; rewrites the scoreboard above
```

CI reruns the free part on every pull request and fails if a metric drops below
[`evals/thresholds.json`](evals/thresholds.json).

## Limits

- **Not legal advice, and not always the law in force.** Answers follow the printed edition: 2026 for
  16 CFR, 2025 for 29 and 45 CFR. Notices cover three known gaps: the vacated 2024 overtime salary
  thresholds, the vacated HIPAA reproductive health care amendments, and HIPAA penalty amounts before
  inflation adjustment. They are written by hand in the manifest, were checked against secondary
  sources only, and are not a complete list.
- **Small test set.** With 48 questions the intervals are wide. Differences of a few points between
  rows are not significant.
- **The questions were written by an AI from the source text** and need review by someone who knows
  these rules before you rely on the scores.
- **The reranker score cannot detect near-miss questions.** On `dev`, some answerable questions score
  lower than unanswerable ones, so declining those depends on the LLM.
- **Images are not read.** The flowchart in 29 CFR part 1904 is skipped.

## Development

```sh
ruff check . && pytest -q
hybrid-rag calibrate        # reranker scores behind the thresholds, dev split only
```

To add a document, put its URL and SHA-256 in [`corpus/manifest.json`](corpus/manifest.json) and run
`hybrid-rag fetch && hybrid-rag index`. The parser is written for the CFR's page layout; other
layouts need their own. The PDFs are public-domain US government works from
[govinfo.gov](https://www.govinfo.gov).
