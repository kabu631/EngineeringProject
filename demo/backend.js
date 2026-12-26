// Answers the page's API calls inside the browser. index.html uses it when it is present.
{
  const at = (path) => new URL(path, document.baseURI).href;
  const get = async (path) => {
    const response = await fetch(at(path));
    if (!response.ok) throw new Error(`Couldn't load ${path} (${response.status}).`);
    return response;
  };
  const once = (make) => {
    let made;
    // A failed download is forgotten, so asking again retries it.
    return () => (made ??= make().catch((error) => { made = undefined; throw error; }));
  };
  const json = (path) => once(async () => (await get(path)).json());
  const lineFiles = {};
  const lines = (doc) => (lineFiles[doc] ??= json(`data/${doc}/lines.json`))();
  const documents = json('data/documents.json');
  const saved = json('data/saved.json');
  const evals = json('data/evals.json');

  let progress = () => {};

  async function download(files) {
    const sizes = await (await get('data/downloads.json')).json();
    const total = files.reduce((sum, f) => sum + sizes[f], 0);
    let received = 0;
    return Promise.all(files.map(async (file) => {
      const bytes = new Uint8Array(sizes[file]);
      let offset = 0;
      for (const reader = (await get(file)).body.getReader(); ;) {
        const { done, value } = await reader.read();
        if (done) break;
        bytes.set(value, offset);
        offset += value.length;
        received += value.length;
        progress(`Downloading the search models, ${Math.round(received / 1e6)} of ${Math.round(total / 1e6)} MB. This happens once.`);
      }
      return bytes;
    }));
  }

  function startWorker(files) {
    const worker = new Worker(at('encoder.js'), { type: 'module' });
    const waiting = new Map();
    let next = 0;
    worker.onmessage = ({ data: { id, result, error } }) => {
      const { resolve, reject } = waiting.get(id);
      waiting.delete(id);
      error ? reject(new Error(error)) : resolve(result);
    };
    worker.onerror = () => {
      for (const { reject } of waiting.values()) reject(new Error('The search models failed to start in this browser.'));
      waiting.clear();
    };
    const call = (method, ...args) => new Promise((resolve, reject) => {
      waiting.set(++next, { resolve, reject });
      worker.postMessage({ id: next, method, args });
    });
    return call('load', files).then(() => call);
  }

  const engine = once(async () => {
    const files = ['lib/ort-wasm-simd-threaded.wasm', 'models/tokenizer.json', 'models/embed.onnx',
      'models/rerank.onnx', 'data/search.json', 'data/vectors.bin', 'data/bm25-chunks.bin', 'data/bm25-scores.bin'];
    const [[runtime, tokenizer, embed, rerank, data, vectors, chunks, scores], { Search }, { rerankInBatches }, { default: stemmers }] =
      await Promise.all([download(files), import(at('search.js')), import(at('batches.js')), import(at('lib/stemmer.mjs'))]);
    progress('Starting the search models');
    // Each worker holds its own copy of the reranker, so stay modest on phones.
    const count = Math.max(1, Math.min(4, (navigator.hardwareConcurrency ?? 2) - 1, navigator.deviceMemory ?? 4));
    const workers = await Promise.all(Array.from({ length: count }, (_, i) =>
      startWorker({ runtime, tokenizer, rerank, ...(i === 0 && { embed }) })));
    const english = stemmers.newStemmer('english');
    return new Search({
      data: JSON.parse(new TextDecoder().decode(data)),
      vectors: new Float32Array(vectors.buffer),
      bm25Chunks: new Uint16Array(chunks.buffer),
      bm25Scores: new Float32Array(scores.buffer),
      stem: (word) => english.stem(word),
      encoder: {
        embed: (text) => workers[0]('embed', text),
        rerank: (question, texts) => rerankInBatches(texts, workers, (call, batch) => call('rerank', question, batch)),
      },
    });
  });

  async function ask({ question, doc_ids: docIds }) {
    if (!docIds.length) {
      const ready = (await saved())[question];
      if (ready) {
        // Get ready for a question of their own, unless they asked to save data.
        if (!navigator.connection?.saveData) engine().catch(() => {});
        return { ...ready, saved: true };
      }
    }
    const search = await engine();
    progress('Searching the regulations');
    return search.ask(question, docIds);
  }

  async function cited(doc, query) {
    const start = +query.get('start'), end = +query.get('end'), context = 3;
    const [file, all] = await Promise.all([lines(doc), documents()]);
    const { citation, title, url } = all.find((d) => d.doc_id === doc);
    const low = Math.max(0, start - context);
    return {
      citation, title, url: `${url}#page=${file.lines[start][0]}`,
      lines: file.lines.slice(low, end + context).map(([page, line, text], i) =>
        ({ page, line, text, cited: low + i >= start && low + i < end })),
    };
  }

  globalThis.ragBackend = {
    onProgress(show) { progress = show; },

    async api(path, body) {
      const url = new URL(path, 'http://demo');
      if (url.pathname === '/api/ask') return ask(body);
      if (url.pathname === '/api/evals') return evals();
      if (url.pathname === '/api/documents') return documents();
      const doc = url.pathname.match(/^\/api\/documents\/([^/]+)\/lines$/);
      if (doc) return cited(doc[1], url.searchParams);
      throw new Error('This needs the full app.');
    },

    // What GET /api/documents/{id}/pages/{n}.png draws on the server.
    async pageImage(doc, page, start, end, focus) {
      const file = await lines(doc);
      const sheet = await createImageBitmap(await (await get(`data/${doc}/${page}.webp`)).blob());
      const [x0, top, x1, bottom] = file.frames[page];
      const scale = sheet.width / (x1 - x0);
      const boxes = file.lines.slice(start, end).filter((l) => l[0] === page).map((l) => l.slice(3));
      let from = top, to = bottom;
      if (focus && boxes.length) {
        from = Math.max(top, Math.min(...boxes.map((b) => b[1])) - file.context);
        to = Math.min(bottom, Math.max(...boxes.map((b) => b[3])) + file.context);
      }
      const canvas = document.createElement('canvas');
      canvas.width = sheet.width;
      canvas.height = Math.round((to - from) * scale);
      const c = canvas.getContext('2d');
      c.drawImage(sheet, 0, -(from - top) * scale);
      c.fillStyle = 'rgb(255 214 0 / 31%)';
      for (const [l, t, r, b] of boxes) c.fillRect((l - x0) * scale, (t - from) * scale, (r - l) * scale, (b - t) * scale);
      return URL.createObjectURL(await new Promise((done) => canvas.toBlob(done)));
    },
  };
}
