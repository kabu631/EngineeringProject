// The question-dependent half of the pipeline, ported from lexical.py, retrieval.py and
// generation.py. Everything else was prepared by `hybrid-rag export-demo`.

const TOKEN = /(\d+\.\d+[a-z]?(?:\([a-z0-9]{1,5}\))*)|(\d[\d,]*(?:\.\d+)?)|([a-z]+(?:'[a-z]+)?)/g;

const citations = (text) =>
  [...new Set([...text.toLowerCase().matchAll(TOKEN)].map((m) => m[1]).filter(Boolean))];

// Highest first; equal scores keep their original order, as numpy's stable sort does.
const top = (scores, k) =>
  scores
    .map((score, i) => [i, score])
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, k);

export class Search {
  // encoder: {embed(text) -> number[], rerank(question, texts) -> number[]}, both async
  constructor({ data, vectors, bm25Chunks, bm25Scores, stem, encoder }) {
    Object.assign(this, data, { vectors, bm25Chunks, bm25Scores, stem, encoder });
    this.stopwords = new Set(data.bm25.stopwords);
  }

  tokenize(text) {
    const tokens = [];
    for (const [, cite, number, word] of text.toLowerCase().replaceAll('’', "'").matchAll(TOKEN)) {
      if (cite) {
        tokens.push(cite.split('(')[0]);
        for (const part of cite.matchAll(/\([a-z0-9]+\)/g))
          tokens.push(cite.slice(0, part.index + part[0].length));
      } else if (number) tokens.push(number.replaceAll(',', ''));
      else if (!this.stopwords.has(word)) tokens.push(this.stem(word));
    }
    return tokens;
  }

  keywordSearch(question, k, allowed) {
    const { vocabulary, offsets } = this.bm25;
    const scores = new Float32Array(this.chunks.length);
    for (const token of this.tokenize(question)) {
      if (!Object.hasOwn(vocabulary, token)) continue;
      const id = vocabulary[token];
      for (let i = offsets[id]; i < offsets[id + 1]; i++)
        scores[this.bm25Chunks[i]] += this.bm25Scores[i];
    }
    return top(Array.from(scores, (s, i) => (allowed(i) ? s : 0)), k).filter(([, s]) => s > 0);
  }

  async vectorSearch(question, k, allowed) {
    const query = await this.encoder.embed(question);
    const scores = this.chunks.map((_, i) => {
      if (!allowed(i)) return -Infinity;
      let sum = 0;
      for (let j = 0, at = i * query.length; j < query.length; j++)
        sum += this.vectors[at + j] * query[j];
      return sum;
    });
    return top(scores, k).filter(([, s]) => s > -Infinity);
  }

  async retrieve(question, docIds) {
    const { candidates, rrf_k, max_named, top_k } = this.settings;
    const allowed = (i) => !docIds.length || docIds.includes(this.chunks[i].doc_id);
    const rankings = [
      this.keywordSearch(question, candidates, allowed),
      await this.vectorSearch(question, candidates, allowed),
    ].map((ranking) => new Map(ranking.map(([i], n) => [i, n + 1])));

    const fused = new Map();
    for (const ranks of rankings)
      for (const [i, rank] of ranks) fused.set(i, (fused.get(i) ?? 0) + 1 / (rrf_k + rank));
    const pool = [...fused].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, candidates);

    const named = new Set(
      citations(question)
        .flatMap((c) => (Object.hasOwn(this.named, c) ? this.named[c] : []))
        .filter(allowed),
    );
    const inPool = new Set(pool.map(([i]) => i));
    const missing = [...named].filter((i) => !inPool.has(i)).sort((a, b) => a - b);
    const hits = [...inPool, ...missing].map((i) => ({
      chunk: this.chunks[i],
      bm25_rank: rankings[0].get(i) ?? null,
      vector_rank: rankings[1].get(i) ?? null,
      named: named.has(i),
      score: -Infinity,
    }));

    const passages = hits.flatMap((hit) => hit.chunk.windows.map((text) => ({ hit, text })));
    const scores = await this.encoder.rerank(question, passages.map((p) => p.text));
    // A chunk is as relevant as its best passage.
    passages.forEach(({ hit }, i) => (hit.score = Math.max(hit.score, scores[i])));
    hits.sort((a, b) => b.score - a.score);
    // A question that cites a paragraph is about that paragraph, whatever the scores say.
    const pinned = hits.filter((h) => h.named).slice(0, max_named);
    return [...pinned, ...hits.filter((h) => !pinned.includes(h))].slice(0, top_k);
  }

  async quote(question, hits) {
    const { passages, extractive_min_score } = this.settings;
    const named = hits.filter((h) => h.named);
    const docs = [...new Set(named.map((h) => h.chunk.doc_id))];
    const exact = citations(question).flatMap((number) =>
      docs.flatMap((doc) => (Object.hasOwn(this.cited[doc], number) ? this.cited[doc][number] : [])),
    );
    if (exact.length) return exact.slice(0, passages);
    const options = (named.length ? named : hits).flatMap((hit) =>
      hit.chunk.paragraphs.map((c) => ({ c, text: `${hit.chunk.heading}\n${c.quote}` })),
    );
    const scores = await this.encoder.rerank(question, options.map((o) => o.text));
    return top(scores, scores.length)
      .filter(([, score]) => named.length || score >= extractive_min_score)
      .slice(0, passages)
      .map(([i]) => options[i].c);
  }

  // Same shape as POST /api/ask.
  async ask(question, docIds = []) {
    const started = performance.now();
    const hits = await this.retrieve(question, docIds);
    const relevant =
      hits.length && (hits[0].named || hits[0].score >= this.settings.min_rerank_score);
    const quotes = relevant ? await this.quote(question, hits) : [];
    const segments = quotes.length
      ? quotes.map((c) => ({ text: `${c.quote}\n\n`, citations: [c] }))
      : [
          {
            text: relevant
              ? "I don't know. No passage matches this question closely."
              : `I don't know. Nothing in the ${docIds.length ? 'selected' : 'indexed'} regulations matches this question.`,
            citations: [],
          },
        ];
    const seen = new Map(quotes.map((c) => [`${c.doc_id}:${c.start}-${c.end}`, c]));
    return {
      question,
      answer: segments.map((s) => s.text).join('').trim(),
      abstained: !quotes.length,
      abstain_reason: quotes.length ? null : relevant ? 'model_abstained' : 'no_evidence',
      generator: 'extractive',
      segments,
      citations: [...seen.values()],
      retrieved: hits.map((h) => ({
        citation: h.chunk.citation,
        bm25_rank: h.bm25_rank,
        vector_rank: h.vector_rank,
        score: h.score,
      })),
      warnings: [],
      notices: [...new Set(quotes.flatMap((c) => c.notices ?? []))].map((n) => this.notices[n]),
      timings_ms: { total: performance.now() - started },
    };
  }
}
