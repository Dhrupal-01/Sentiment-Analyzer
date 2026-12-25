import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  LABEL_ORDER,
  LIVE_MODEL_FILE,
  LIVE_MODEL_OPTIONS,
  type LiveLabel,
  occlusion,
  softmax,
  topLabel,
} from '../lib/liveModel';

const ID2LABEL = { '0': 'negative', '1': 'neutral', '2': 'positive' };

describe('softmax', () => {
  it('labels each probability by the class id2label gives it', () => {
    const p = softmax([0, 1, 2], ID2LABEL);
    const total = Math.exp(0) + Math.exp(1) + Math.exp(2);
    expect(p.negative).toBeCloseTo(1 / total, 15);
    expect(p.neutral).toBeCloseTo(Math.E / total, 15);
    expect(p.positive).toBeCloseTo(Math.E ** 2 / total, 15);
  });

  it('follows id2label whatever order the classes are in', () => {
    const p = softmax([2, 1, 0], { '0': 'positive', '1': 'neutral', '2': 'negative' });
    expect(topLabel(p)).toBe('positive');
    expect(p.positive).toBeCloseTo(Math.E ** 2 / (1 + Math.E + Math.E ** 2), 15);
  });

  it('refuses a class that is not a sentiment label', () => {
    expect(() => softmax([0, 1], { '0': 'negative', '1': 'LABEL_1' })).toThrow(
      /not a sentiment label/
    );
  });
});

describe('topLabel', () => {
  it('breaks a tie in LABEL_ORDER, as the Python model does', () => {
    expect(LABEL_ORDER).toEqual(['positive', 'neutral', 'negative']);
    expect(topLabel({ negative: 0.4, neutral: 0.4, positive: 0.2 })).toBe('neutral');
    expect(topLabel({ negative: 0.4, neutral: 0.2, positive: 0.4 })).toBe('positive');
    expect(topLabel({ negative: 0.5, neutral: 0.3, positive: 0.2 })).toBe('negative');
  });
});

/** A fake model: P(positive) grows with each "up", whatever else the text holds. */
function fakeScore(seen: string[]) {
  return async (text: string): Promise<Record<LiveLabel, number>> => {
    seen.push(text);
    const ups = (text.match(/\bup\b/g) ?? []).length;
    const positive = 0.2 + 0.3 * ups;
    return { positive, neutral: 0.9 - positive, negative: 0.1 };
  };
}

describe('occlusion, as src/news_sentiment/explain/occlusion.py runs it for "predicted"', () => {
  it("deletes each word in turn and weighs it by the drop in the full text's label", async () => {
    const seen: string[] = [];

    const e = await occlusion('  shares  up, up ', fakeScore(seen));

    expect(e.text).toBe('shares up, up');
    expect(e.words).toEqual(['shares', 'up', ',', 'up']);
    expect(e.label).toBe('positive');
    // The texts Python's rebuild_text gives for each deletion.
    expect(seen).toEqual(['shares up, up', 'up, up', 'shares , up', 'shares up up', 'shares up,']);
    const expected = [0, 0.3, 0, 0.3];
    e.weights.forEach((w, i) => expect(w).toBeCloseTo(expected[i] as number, 12));
  });

  it("keeps the full text's label when a deletion changes the top label", async () => {
    const seen: string[] = [];

    const e = await occlusion('up', fakeScore(seen));

    // Without its only word the text is "", which the model scores, as Python's does.
    expect(seen).toEqual(['up', '']);
    expect(e.label).toBe('positive');
    expect(e.weights[0]).toBeCloseTo(0.3, 12);
  });
});

describe("the browser's ONNX Runtime", () => {
  it('is the version transformers.js depends on, and both are pinned exactly', () => {
    const lock = JSON.parse(
      readFileSync(resolve(__dirname, '../../package-lock.json'), 'utf-8')
    ) as { packages: Record<string, { version?: string; dependencies?: Record<string, string> }> };
    const root = lock.packages['']?.dependencies ?? {};
    const transformers = lock.packages['node_modules/@huggingface/transformers'];
    const ort = lock.packages['node_modules/onnxruntime-web'];

    expect(root['@huggingface/transformers']).toBe(transformers?.version);
    expect(root['onnxruntime-web']).toBe(transformers?.dependencies?.['onnxruntime-web']);
    expect(ort?.version).toBe(root['onnxruntime-web']);
  });
});

describe('the file the site loads', () => {
  it('is the one transformers.js picks under the options the site loads with', async () => {
    const { ModelRegistry } = await import('@huggingface/transformers');
    // The config of a RoBERTa classifier, as the repository's config.json gives it.
    const config = { model_type: 'roberta', architectures: ['RobertaForSequenceClassification'] };
    const files = await ModelRegistry.get_model_files('any', {
      config: config as never,
      ...LIVE_MODEL_OPTIONS,
    });
    expect(files.filter((f) => f.endsWith('.onnx'))).toEqual([LIVE_MODEL_FILE]);
  });
});
