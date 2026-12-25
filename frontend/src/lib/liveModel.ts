/**
 * The live model: DistilRoBERTa fine-tuned on SEntFiN, as int8 ONNX, run in the browser with
 * transformers.js (ADR-070, ADR-071). Nothing here runs until a visitor opens Try a headline:
 * the library, the ONNX Runtime files and the model are all loaded on first use.
 *
 * Only the model's weights are int8; its activations stay float32, so onnxruntime-web here and
 * Python's ONNX path (scripts/demo_model.py) compute the same graph. Every text is scored
 * alone, as Python's ONNX path scores it.
 */
import ortMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { normalizeWhitespace, rebuildText, tokenizeWithSpans } from './textSpans';

export type LiveLabel = 'negative' | 'neutral' | 'positive';

/** Order in which a tie between two labels is broken, as HFTransformerModel breaks it. */
export const LABEL_ORDER: readonly LiveLabel[] = ['positive', 'neutral', 'negative'];

/** The file of the repository the page loads: the int8 model that reports/demo/ measured. */
export const LIVE_MODEL_FILE = 'onnx/model_int8.onnx';

/** The options the model is loaded with; under them transformers.js picks LIVE_MODEL_FILE. */
export const LIVE_MODEL_OPTIONS = { dtype: 'int8', device: 'wasm' } as const;

export interface LiveSource {
  /** A Hugging Face model id, or, with localRoot, a folder name under it. */
  modelId: string;
  /**
   * The commit of the repository to load, which reports/demo/hub_check.json checked. Needed for
   * the Hub; a local folder has none.
   */
  revision?: string;
  /** URL path of a folder of local models; the checks load from it instead of the Hub. */
  localRoot?: string;
}

export interface LivePrediction {
  label: LiveLabel;
  probabilities: Record<LiveLabel, number>;
}

export interface LiveExplanation extends LivePrediction {
  text: string;
  words: string[];
  /** Per word: P(label | headline) − P(label | headline without the word). */
  weights: number[];
}

export interface LoadProgress {
  loaded: number;
  total: number;
}

export interface LiveModel {
  predict(text: string): Promise<LivePrediction>;
  /** Leave-one-out occlusion of the predicted label's probability, as the evaluation ran it. */
  explain(text: string): Promise<LiveExplanation>;
  versions: { transformers: string; onnxruntime: string };
}

/** The label with the highest probability; ties go to the first in LABEL_ORDER. */
export function topLabel(probabilities: Record<LiveLabel, number>): LiveLabel {
  let best: LiveLabel = LABEL_ORDER[0] as LiveLabel;
  for (const label of LABEL_ORDER) {
    if (probabilities[label] > probabilities[best]) best = label;
  }
  return best;
}

/** Softmax of the logits in double precision, labelled by the model's id2label. */
export function softmax(
  logits: ArrayLike<number>,
  id2label: Record<string, string>
): Record<LiveLabel, number> {
  const values = Array.from(logits);
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  const out: Record<LiveLabel, number> = { negative: 0, neutral: 0, positive: 0 };
  exps.forEach((e, i) => {
    const label = id2label[String(i)] as LiveLabel;
    if (!(label in out))
      throw new Error(`The model's class ${i} is ${label}, not a sentiment label`);
    out[label] = e / sum;
  });
  return out;
}

/**
 * Occlusion of the predicted label's probability: each word is deleted in turn and the text
 * is scored again (src/news_sentiment/explain/occlusion.py, target "predicted").
 */
export async function occlusion(
  text: string,
  score: (text: string) => Promise<Record<LiveLabel, number>>
): Promise<LiveExplanation> {
  const clean = normalizeWhitespace(text);
  const spans = tokenizeWithSpans(clean);
  const probabilities = await score(clean);
  const label = topLabel(probabilities);
  const every = spans.map((_, i) => i);
  const weights: number[] = [];
  for (const i of every) {
    const without = rebuildText(clean, spans, new Set(every.filter((j) => j !== i)));
    weights.push(probabilities[label] - (await score(without))[label]);
  }
  return { text: clean, words: spans.map((s) => s.token), weights, label, probabilities };
}

export async function loadLiveModel(
  source: LiveSource,
  onProgress?: (progress: LoadProgress) => void
): Promise<LiveModel> {
  const local = source.localRoot !== undefined;
  if (!local && !source.revision) {
    throw new Error('The live model must be loaded at a commit of its repository.');
  }
  const tf = await import('@huggingface/transformers');
  tf.env.allowLocalModels = local;
  tf.env.allowRemoteModels = !local;
  if (source.localRoot !== undefined) tf.env.localModelPath = source.localRoot;
  const wasm = tf.env.backends.onnx.wasm;
  if (!wasm) throw new Error('This browser cannot run ONNX Runtime with WebAssembly.');
  // The ONNX Runtime files come with the site, not from a CDN.
  wasm.wasmPaths = { mjs: ortMjs, wasm: ortWasm };
  wasm.numThreads = 1;

  const files: Record<string, LoadProgress> = {};
  const progress_callback = (info: {
    status: string;
    file?: string;
    loaded?: number;
    total?: number;
  }) => {
    if (info.status !== 'progress' || !info.file) return;
    files[info.file] = { loaded: info.loaded ?? 0, total: info.total ?? 0 };
    const all = Object.values(files);
    onProgress?.({
      loaded: all.reduce((a, f) => a + f.loaded, 0),
      total: all.reduce((a, f) => a + f.total, 0),
    });
  };
  const pinned = source.revision !== undefined ? { revision: source.revision } : {};
  const tokenizer = await tf.AutoTokenizer.from_pretrained(source.modelId, {
    ...pinned,
    progress_callback,
  });
  const model = await tf.AutoModelForSequenceClassification.from_pretrained(source.modelId, {
    ...LIVE_MODEL_OPTIONS,
    ...pinned,
    progress_callback,
  });
  const id2label = (model.config as unknown as { id2label: Record<string, string> }).id2label;

  const score = async (text: string): Promise<Record<LiveLabel, number>> => {
    const inputs = tokenizer(text, { truncation: true });
    const output = (await model(inputs)) as { logits: { data: ArrayLike<number> } };
    return softmax(output.logits.data, id2label);
  };

  return {
    async predict(text) {
      const probabilities = await score(normalizeWhitespace(text));
      return { label: topLabel(probabilities), probabilities };
    },
    explain: (text) => occlusion(text, score),
    versions: {
      transformers: tf.env.version,
      onnxruntime: String(tf.env.backends.onnx.versions?.web ?? 'unknown'),
    },
  };
}
