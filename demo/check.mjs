// Ask the exported demo every held-out test question, in Node, with the same code and models the
// browser runs. Usage: node demo/check.mjs SITE ANSWERS.jsonl  (then `hybrid-rag score-demo`)

import { readFile, writeFile } from 'node:fs/promises';
import { availableParallelism } from 'node:os';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

if (isMainThread) {
  const [site, out] = process.argv.slice(2);
  const dataset = await readFile(new URL('../evals/dataset.jsonl', import.meta.url), 'utf8');
  const cases = dataset.trim().split('\n').map((l) => JSON.parse(l)).filter((c) => c.split === 'test');
  const answers = [];
  await Promise.all(
    Array.from({ length: Math.min(4, availableParallelism()) }, () =>
      new Promise((done, fail) => {
        const worker = new Worker(new URL(import.meta.url), { workerData: { site: resolve(site) } });
        const next = () => {
          const c = cases.shift();
          worker.postMessage(c ? { id: c.id, question: c.question } : null);
        };
        worker.on('message', (m) => { if (m.answer) answers.push(m); next(); });
        worker.on('error', fail);
        worker.on('exit', (code) => (code ? fail(new Error(`worker exited with ${code}`)) : done()));
      }),
    ),
  );
  await writeFile(out, answers.map((a) => JSON.stringify(a) + '\n').join(''));
  const times = answers.map((a) => a.answer.timings_ms.total).sort((a, b) => a - b);
  console.log(`${answers.length} answers, median ${Math.round(times[times.length >> 1])} ms on one thread`);
} else {
  const { site } = workerData;
  const file = async (path) => new Uint8Array(await readFile(`${site}/${path}`));
  const load = (path) => import(pathToFileURL(`${site}/${path}`));
  const { Encoder } = await load('encoder.js');
  const { rerankInBatches } = await load('batches.js');
  const { Search } = await load('search.js');
  const { default: stemmers } = await load('lib/stemmer.mjs');
  const encoder = await Encoder.load({
    runtime: await file('lib/ort-wasm-simd-threaded.wasm'),
    tokenizer: await file('models/tokenizer.json'),
    embed: await file('models/embed.onnx'),
    rerank: await file('models/rerank.onnx'),
  });
  const english = stemmers.newStemmer('english');
  const search = new Search({
    data: JSON.parse(await readFile(`${site}/data/search.json`, 'utf8')),
    vectors: new Float32Array((await file('data/vectors.bin')).buffer),
    bm25Chunks: new Uint16Array((await file('data/bm25-chunks.bin')).buffer),
    bm25Scores: new Float32Array((await file('data/bm25-scores.bin')).buffer),
    stem: (word) => english.stem(word),
    encoder: {
      embed: (text) => encoder.embed(text),
      rerank: (question, texts) => rerankInBatches(texts, [encoder], (e, batch) => e.rerank(question, batch)),
    },
  });
  parentPort.on('message', async (c) => {
    if (!c) return parentPort.close();
    parentPort.postMessage({ id: c.id, answer: await search.ask(c.question) });
  });
  parentPort.postMessage({});
}
