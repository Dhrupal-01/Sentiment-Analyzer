import { useState, type FormEvent } from 'react';
import { DataText, Num } from '../components/Num';
import { Count } from '../components/ResultCells';
import { StrongestWords, WeightLegend, WordWeights } from '../components/WordWeights';
import { Notice, SentimentLabel } from '../components/primitives';
import type { SiteData } from '../data/siteData';
import { fixed, megabytes, plain, scientific } from '../lib/format';
import {
  LABEL_ORDER,
  loadLiveModel,
  type LiveExplanation,
  type LiveModel,
  type LoadProgress,
} from '../lib/liveModel';
import { modelNamer } from '../lib/site';

type Loader = typeof loadLiveModel;

type ModelState =
  | { status: 'idle' }
  | { status: 'loading'; progress: LoadProgress | null }
  | { status: 'ready'; model: LiveModel }
  | { status: 'failed'; error: string };

type Result =
  | { status: 'none' }
  | { status: 'running' }
  | { status: 'done'; explanation: LiveExplanation }
  | { status: 'failed'; error: string };

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Try a headline: the SEntFiN model, as int8 ONNX, run in the visitor's browser. Nothing is
 * downloaded until the visitor asks for it, and the page says first how large the download is.
 */
export default function TryPage({ data, load = loadLiveModel }: { data: SiteData; load?: Loader }) {
  const live = data.live_model;
  const name = modelNamer(data)(data.default_model);
  const [state, setState] = useState<ModelState>({ status: 'idle' });

  const download = () => {
    setState({ status: 'loading', progress: null });
    const source = live.revision
      ? { modelId: live.repo, revision: live.revision }
      : { modelId: live.repo };
    load(source, (progress) => setState({ status: 'loading', progress })).then(
      (model) => setState({ status: 'ready', model }),
      (error: unknown) => setState({ status: 'failed', error: message(error) })
    );
  };

  return (
    <div className="page">
      <header className="page-head">
        <h1>Try a headline</h1>
        <p>
          Type a financial headline to see the label {name} gives it, and which of its words moved
          that label&rsquo;s probability.
        </p>
      </header>

      <div className="try-facts">
        <section className="try-fact" aria-labelledby="private">
          <h2 id="private">It runs on your device</h2>
          <p>
            The model runs in this page, in your browser, and sends nothing anywhere: what you type
            never leaves your device. When you ask for the model, your browser downloads it from
            Hugging Face, and the code that runs it from this site. Nothing else is requested.
          </p>
        </section>
        <section className="try-fact" aria-labelledby="differs">
          <h2 id="differs">It is not exactly the evaluated model</h2>
          <p>
            The live model is {name} with its weights quantized to int8, one byte each, so that it
            downloads quickly. On SEntFiN single test (<Count value={live.headlines} /> headlines)
            its macro-F1 is <Num value={live.macro_f1_int8} as={(x) => plain(x, 4)} />, against{' '}
            <Num value={live.macro_f1_pytorch} as={(x) => plain(x, 4)} /> for the evaluated model: a
            drop of <Num value={live.macro_f1_drop} as={(x) => plain(x, 4)} />, within the limit of{' '}
            <Num value={live.drop_limit} as={(x) => plain(x, 2)} /> set before the check. It gives
            the evaluated model&rsquo;s label on <Count value={live.labels_as_pytorch} /> of those
            headlines.
          </p>
          <p className="notes">
            In a check in headless Chrome on <Count value={live.browser_check.headlines} /> SEntFiN
            test headlines, this page gave the label Python gave on{' '}
            <Count value={live.browser_check.labels_equal} /> of them, with probabilities within{' '}
            <Num value={live.browser_check.largest_probability_gap} as={scientific} /> and word
            weights within <Num value={live.browser_check.largest_weight_gap} as={scientific} /> of
            Python&rsquo;s (the tolerance was{' '}
            <Num value={live.browser_check.tolerance} as={(x) => plain(x, 3)} />
            ).
          </p>
        </section>
      </div>

      {state.status === 'idle' ? (
        <section className="panel panel--pad try-download" aria-labelledby="download">
          <h2 id="download">Download the model first</h2>
          <p>
            The model file is <Num value={live.bytes} as={megabytes} /> (
            <Count value={live.bytes} /> bytes), from the public repository{' '}
            <a href={`https://huggingface.co/${live.repo}`}>
              <DataText>{live.repo}</DataText>
            </a>
            . Its tokenizer files, and the code that runs the model, which comes from this site, add
            several megabytes more. On mobile data, it all counts against your allowance. Your
            browser may keep a copy, so a later visit need not download it again.
          </p>
          <button type="button" className="button button--primary" onClick={download}>
            <span>
              Download the model (<Num value={live.bytes} as={megabytes} />)
            </span>
          </button>
        </section>
      ) : null}

      {state.status === 'loading' ? <Loading progress={state.progress} /> : null}

      {state.status === 'failed' ? (
        <Notice
          tone="error"
          title="The model could not be loaded"
          actions={
            <button type="button" className="button" onClick={download}>
              Try again
            </button>
          }
        >
          {state.error}
        </Notice>
      ) : null}

      {state.status === 'ready' ? <Analyzer model={state.model} data={data} /> : null}
    </div>
  );
}

function Loading({ progress }: { progress: LoadProgress | null }) {
  const known = progress !== null && progress.total > 0;
  return (
    <section className="panel panel--pad" aria-live="polite" data-untraced="">
      <h2 className="try-h2">Loading the model</h2>
      <progress
        className="try-progress"
        max={known ? progress.total : undefined}
        value={known ? progress.loaded : undefined}
        aria-label="Download progress"
      />
      <p className="notes">
        {known
          ? `${megabytes(progress.loaded)} of ${megabytes(progress.total)} downloaded`
          : 'Starting the download'}
      </p>
    </section>
  );
}

function Analyzer({ model, data }: { model: LiveModel; data: SiteData }) {
  const [text, setText] = useState('');
  const [result, setResult] = useState<Result>({ status: 'none' });

  const busy = result.status === 'running';
  const analyze = (headline: string) => {
    if (busy) return;
    setResult({ status: 'running' });
    model.explain(headline).then(
      (explanation) => setResult({ status: 'done', explanation }),
      (error: unknown) => setResult({ status: 'failed', error: message(error) })
    );
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (text.trim() !== '') analyze(text);
  };

  return (
    <section className="section" aria-labelledby="analyze">
      <h2 id="analyze" className="visually-hidden">
        Analyze a headline
      </h2>
      <form className="panel panel--pad try-form" onSubmit={submit}>
        <label className="field">
          <span>Headline</span>
          <textarea
            className="input try-input"
            rows={2}
            value={text}
            readOnly={busy}
            onChange={(e) => setText(e.target.value)}
          />
        </label>
        <div className="try-examples">
          <span className="notes">Or take a SEntFiN test headline:</span>
          {data.live_model.examples.map((example) => (
            <button
              key={example.id}
              type="button"
              className="chip"
              disabled={busy}
              onClick={() => {
                setText(example.text);
                analyze(example.text);
              }}
            >
              <DataText>{example.text}</DataText>
            </button>
          ))}
        </div>
        <button
          type="submit"
          className="button button--primary"
          disabled={text.trim() === '' || busy}
        >
          {busy ? 'Analyzing' : 'Analyze'}
        </button>
      </form>

      {result.status === 'failed' ? (
        <Notice tone="error" title="The headline could not be analyzed">
          {result.error}
        </Notice>
      ) : null}
      {result.status === 'done' ? (
        <LiveResult explanation={result.explanation} versions={model.versions} />
      ) : null}
    </section>
  );
}

function LiveResult({
  explanation,
  versions,
}: {
  explanation: LiveExplanation;
  versions: LiveModel['versions'];
}) {
  const e = explanation;
  return (
    <div className="panel panel--pad try-result" aria-live="polite" data-untraced="">
      <p className="try-label">
        Label <SentimentLabel label={e.label} />
      </p>
      <dl className="try-probs">
        {LABEL_ORDER.map((label) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>
              <span
                className="try-probs__bar"
                style={{ width: `${e.probabilities[label] * 100}%` }}
              />
              <span className="try-probs__value">{fixed(e.probabilities[label], 3)}</span>
            </dd>
          </div>
        ))}
      </dl>
      <h3 className="try-h3">Which words moved it: occlusion</h3>
      <WeightLegend label={e.label} />
      <WordWeights text={e.text} words={e.words} weights={e.weights} live />
      <StrongestWords words={e.words} weights={e.weights} live />
      <p className="notes">
        Each word is deleted in turn and the headline scored again. A word&rsquo;s weight is how
        much the probability of the label falls without it, as the study&rsquo;s evaluation ran
        occlusion. This explanation is computed live and is not part of the evaluation.
      </p>
      <p className="notes">
        Computed with transformers.js {versions.transformers} and ONNX Runtime Web{' '}
        {versions.onnxruntime}.
      </p>
    </div>
  );
}
