/**
 * What loadLiveModel asks transformers.js for. The library is replaced here, so the test sees
 * each request the loader makes; liveModel.test.ts checks which file those options select.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { LIVE_MODEL_OPTIONS, loadLiveModel } from '../lib/liveModel';

const hub = vi.hoisted(() => ({
  requests: [] as { kind: string; id: string; options: Record<string, unknown> }[],
  versions: {} as Record<string, string>,
}));

vi.mock('@huggingface/transformers', () => ({
  env: {
    allowLocalModels: true,
    allowRemoteModels: false,
    localModelPath: '',
    version: '4.3.2',
    backends: {
      onnx: {
        wasm: {},
        get versions() {
          return hub.versions;
        },
      },
    },
  },
  AutoTokenizer: {
    from_pretrained: async (id: string, options: Record<string, unknown>) => {
      hub.requests.push({ kind: 'tokenizer', id, options });
      return () => ({});
    },
  },
  AutoModelForSequenceClassification: {
    from_pretrained: async (id: string, options: Record<string, unknown>) => {
      hub.requests.push({ kind: 'model', id, options });
      return { config: { id2label: { '0': 'negative', '1': 'neutral', '2': 'positive' } } };
    },
  },
}));

beforeEach(() => {
  hub.requests = [];
  hub.versions = { web: '1.31.0' };
});

describe('loadLiveModel', () => {
  it('asks for the repository at the commit it is given, with the options of the file', async () => {
    await loadLiveModel({ modelId: 'owner/repo', revision: 'abc123' });
    expect(hub.requests.map((r) => [r.kind, r.id, r.options.revision])).toEqual([
      ['tokenizer', 'owner/repo', 'abc123'],
      ['model', 'owner/repo', 'abc123'],
    ]);
    expect(hub.requests[1]?.options).toMatchObject(LIVE_MODEL_OPTIONS);
  });

  it('refuses to load from the Hub without the commit to load', async () => {
    await expect(loadLiveModel({ modelId: 'owner/repo' })).rejects.toThrow(
      'The live model must be loaded at a commit of its repository.'
    );
    expect(hub.requests).toEqual([]);
  });

  it('loads a local folder, as the browser check does, without a commit', async () => {
    await loadLiveModel({ modelId: 'folder', localRoot: '/__check/models/' });
    expect(hub.requests.map((r) => r.options.revision)).toEqual([undefined, undefined]);
  });

  it('gives the version of ONNX Runtime it ran, or says it is unknown', async () => {
    expect((await loadLiveModel({ modelId: 'owner/repo', revision: 'abc' })).versions).toEqual({
      transformers: '4.3.2',
      onnxruntime: '1.31.0',
    });
    hub.versions = {};
    const model = await loadLiveModel({ modelId: 'owner/repo', revision: 'abc' });
    expect(model.versions.onnxruntime).toBe('unknown');
  });
});
