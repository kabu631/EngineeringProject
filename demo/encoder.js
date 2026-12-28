// The two ONNX models. Runs as a web worker in the page and as a plain module in check.mjs.

import * as ort from './lib/ort.mjs';
import { Tokenizer } from './lib/tokenizers.mjs';

const MAX_TOKENS = 512;

export class Encoder {
  // files: {runtime, tokenizer, embed?, rerank}, each a Uint8Array
  static async load(files) {
    ort.env.wasm.numThreads = 1; // GitHub Pages can't enable threads; the page runs several workers
    ort.env.wasm.wasmPaths = new URL('./lib/', import.meta.url).href;
    ort.env.wasm.wasmBinary = files.runtime;
    const self = new Encoder();
    self.tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(files.tokenizer)), {});
    const open = (bytes) => ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    if (files.embed) self.embedder = await open(files.embed);
    self.reranker = await open(files.rerank);
    return self;
  }

  feeds(texts, pairs) {
    const encoded = texts.map((text, i) => {
      const e = this.tokenizer.encode(text, { text_pair: pairs?.[i], return_token_type_ids: true });
      if (e.ids.length <= MAX_TOKENS) return e;
      return { // cut the end of the passage, keep the closing [SEP]
        ids: [...e.ids.slice(0, MAX_TOKENS - 1), e.ids.at(-1)],
        token_type_ids: e.token_type_ids.slice(0, MAX_TOKENS),
      };
    });
    const width = Math.max(...encoded.map((e) => e.ids.length));
    const tensor = (value) => {
      const flat = new BigInt64Array(encoded.length * width);
      encoded.forEach((e, row) =>
        e.ids.forEach((_, i) => (flat[row * width + i] = BigInt(value(e, i)))),
      );
      return new ort.Tensor('int64', flat, [encoded.length, width]);
    };
    return {
      input_ids: tensor((e, i) => e.ids[i]),
      attention_mask: tensor(() => 1),
      token_type_ids: tensor((e, i) => e.token_type_ids[i]),
    };
  }

  async embed(text) {
    const { last_hidden_state } = await this.embedder.run(this.feeds([text]));
    const vector = Array.from(last_hidden_state.data.slice(0, last_hidden_state.dims[2]));
    const length = Math.hypot(...vector);
    return vector.map((v) => v / length);
  }

  async rerank(question, texts) {
    const { logits } = await this.reranker.run(this.feeds(texts.map(() => question), texts));
    return Array.from(logits.data);
  }
}

if (typeof WorkerGlobalScope !== 'undefined') {
  let encoder;
  self.onmessage = async ({ data: { id, method, args } }) => {
    try {
      let result;
      if (method === 'load') encoder = await Encoder.load(...args);
      else result = await encoder[method](...args);
      self.postMessage({ id, result });
    } catch (error) {
      self.postMessage({ id, error: String(error?.message ?? error) });
    }
  };
}
