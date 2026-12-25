/**
 * The browser check (ADR-071): the site's own live-model code, run in a real browser on the
 * headlines scripts/browser-check.mjs serves, from the local model folder it serves.
 */
import { loadLiveModel } from '../lib/liveModel';

interface CheckInput {
  modelId: string;
  localRoot: string;
  headlines: { id: number; text: string }[];
}

declare global {
  interface Window {
    __browserCheck?: { done: true; error?: string; [key: string]: unknown };
  }
}

async function run(): Promise<void> {
  const input = (await (await fetch('/__check/input.json')).json()) as CheckInput;
  const model = await loadLiveModel({ modelId: input.modelId, localRoot: input.localRoot });
  const results = [];
  for (const headline of input.headlines) {
    const explanation = await model.explain(headline.text);
    results.push({ id: headline.id, ...explanation });
  }
  window.__browserCheck = { done: true, versions: model.versions, results };
}

run().catch((error: unknown) => {
  window.__browserCheck = {
    done: true,
    error: error instanceof Error ? (error.stack ?? error.message) : String(error),
  };
});
