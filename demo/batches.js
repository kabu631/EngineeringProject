// Passages of similar length share a batch, because a batch is padded to its longest text.
// `run` scores one batch; batches are handed out longest first so that workers finish together.
export async function rerankInBatches(texts, workers, run, size = 6) {
  const order = texts.map((_, i) => i).sort((a, b) => texts[b].length - texts[a].length);
  const scores = new Array(texts.length);
  await Promise.all(
    workers.map(async (worker) => {
      while (order.length) {
        const batch = order.splice(0, size);
        const found = await run(worker, batch.map((i) => texts[i]));
        batch.forEach((i, n) => (scores[i] = found[n]));
      }
    }),
  );
  return scores;
}
