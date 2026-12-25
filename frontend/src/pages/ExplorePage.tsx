import { useMemo, useState } from 'react';
import { DataText, Num } from '../components/Num';
import { Count, Tag } from '../components/ResultCells';
import { StrongestWords, WeightLegend, WordWeights } from '../components/WordWeights';
import { SentimentLabel } from '../components/primitives';
import type { ExplanationItem, SiteData, SiteDataset } from '../data/siteData';
import { plain, scientific } from '../lib/format';
import { byKey, modelNamer } from '../lib/site';

const PAGE_SIZE = 20;

type Namer = (key: string) => string;

export default function ExplorePage({ data }: { data: SiteData }) {
  const name = modelNamer(data);
  const sets = data.explore.sets;
  const dataset = byKey(data.datasets);
  const [setKey, setSetKey] = useState(sets[0]?.key ?? '');
  const [query, setQuery] = useState('');
  const [explainedOnly, setExplainedOnly] = useState(false);
  const [page, setPage] = useState(0);
  const set = sets.find((s) => s.key === setKey) ?? sets[0];
  const explanations = useMemo(() => indexExplanations(data), [data]);
  const explainedSet = data.explore.explanations.set;

  const items = useMemo(() => {
    if (!set) return [];
    const q = query.trim().toLowerCase();
    return set.items.filter(
      (item) =>
        (q === '' || item.text.toLowerCase().includes(q)) &&
        (!explainedOnly || (set.key === explainedSet && explanations.has(item.id)))
    );
  }, [set, query, explainedOnly, explanations, explainedSet]);

  if (!set) return null;
  const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
  const current = Math.min(page, pages - 1);
  const shown = items.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE);
  const contaminated = data.results.domain_gap.rows
    .filter((r) => r.phrasebank_status === 'contaminated')
    .map((r) => name(r.model));

  return (
    <div className="page">
      <header className="page-head">
        <h1>Explore the headlines</h1>
        <p>
          Every test headline of the study, with its label and each model&rsquo;s label. For the
          headlines of the faithfulness sample, see which words each explanation method weighed.
        </p>
      </header>

      <div className="toolbar">
        <label className="field">
          <span>Test set</span>
          <select
            className="select"
            value={set.key}
            onChange={(e) => {
              setSetKey(e.target.value);
              setPage(0);
              setExplainedOnly(false);
            }}
          >
            {sets.map((s) => (
              <option key={s.key} value={s.key}>
                {dataset(s.key).title}
              </option>
            ))}
          </select>
        </label>
        <label className="field toolbar__grow">
          <span>Search the headlines</span>
          <input
            className="input"
            type="search"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setPage(0);
            }}
          />
        </label>
        {set.key === explainedSet ? (
          <label className="check">
            <input
              type="checkbox"
              checked={explainedOnly}
              onChange={(e) => {
                setExplainedOnly(e.target.checked);
                setPage(0);
              }}
            />
            Only headlines with explanations
          </label>
        ) : null}
      </div>

      <SetNote dataset={dataset(set.key)} contaminated={contaminated} />
      {set.key === explainedSet ? <RecomputeNote data={data} name={name} /> : null}

      {shown.length === 0 ? (
        <p className="notes">No headline matches.</p>
      ) : (
        <ol className="items">
          {shown.map((item) => (
            <li key={item.id} className="item">
              <p className="item__text">
                <DataText>{item.text}</DataText>
              </p>
              <p className="item__gold">
                Label <SentimentLabel label={item.label} />
              </p>
              <ul className="preds" aria-label="Each model's label">
                {set.models.map((model, i) => {
                  const predicted = item.predictions[i];
                  if (!predicted) return null;
                  return (
                    <li key={model} data-right={predicted === item.label}>
                      <span className="preds__model">{name(model)}</span>
                      <SentimentLabel label={predicted} />
                      {predicted === item.label ? null : (
                        <span className="visually-hidden"> (not the label)</span>
                      )}
                    </li>
                  );
                })}
              </ul>
              {set.key === explainedSet && explanations.has(item.id) ? (
                <Explanations
                  text={item.text}
                  byModel={explanations.get(item.id) ?? new Map()}
                  data={data}
                  name={name}
                />
              ) : null}
            </li>
          ))}
        </ol>
      )}

      <nav className="pager" aria-label="Pages" data-untraced="">
        <button
          type="button"
          className="button"
          disabled={current === 0}
          onClick={() => setPage(current - 1)}
        >
          Previous
        </button>
        <span>
          Page {current + 1} of {pages} ({items.length} headlines)
        </span>
        <button
          type="button"
          className="button"
          disabled={current >= pages - 1}
          onClick={() => setPage(current + 1)}
        >
          Next
        </button>
      </nav>

      <Credits datasets={data.datasets} />
    </div>
  );
}

/** The explanations of each headline, by model, in the site's order of models. */
function indexExplanations(data: SiteData): Map<number, Map<string, ExplanationItem>> {
  const index = new Map<number, Map<string, ExplanationItem>>();
  for (const item of data.explore.explanations.items) {
    const byModel = index.get(item.id) ?? new Map<string, ExplanationItem>();
    byModel.set(item.model, item);
    index.set(item.id, byModel);
  }
  return index;
}

function SetNote({ dataset, contaminated }: { dataset: SiteDataset; contaminated: string[] }) {
  const sentfin = dataset.text_owner !== null;
  return (
    <div className="notes">
      <p>
        <Count value={dataset.items} /> test headlines of <DataText>{dataset.name}</DataText>, each
        with the label its authors gave and the label each model predicted in the study&rsquo;s run.
        Nothing on this page is scored again.
      </p>
      {sentfin ? (
        <p>
          A SEntFiN label describes the company the headline names, and a regulator or government
          body is labelled neutral by rule.
        </p>
      ) : (
        <p>
          {contaminated.join(', ')} was trained on the Financial PhraseBank, so its labels here are
          on its own training data. Models trained on SEntFiN were not scored on the PhraseBank.
        </p>
      )}
    </div>
  );
}

function RecomputeNote({ data, name }: { data: SiteData; name: Namer }) {
  const e = data.explore.explanations;
  const r = e.recomputed;
  const methods = data.results.faithfulness.methods.filter((m) => e.methods.includes(m.key));
  return (
    <div className="notes notes--box">
      <p>
        <strong>Explanations.</strong> For the{' '}
        <Count value={data.results.faithfulness.sample_size} /> headlines of the faithfulness
        sample, each of {e.models.map(name).join(' and ')} has three explanations, from{' '}
        {methods.map((m) => m.title).join(', ')}. Each explains the probability of the label the
        model predicted for the whole headline. Its normalized comprehensiveness is the faithfulness
        run&rsquo;s own score: zero is the worst deletion order for that headline, one the best.
      </p>
      {methods
        .filter((m) => m.approximation)
        .map((m) => (
          <p key={m.key}>
            {m.title} is an approximation: <DataText>{m.approximation ?? ''}</DataText>.
          </p>
        ))}
      <p>
        The highlighted words were recomputed (ADR-069). The faithfulness run saved its scores but
        not its word weights, so the weights were computed again later, with the run&rsquo;s code,
        model weights, data and settings, on another device. On <Count value={r.check_headlines} />{' '}
        headlines per model the whole evaluation was run again: each normalized comprehensiveness
        came within <Num value={r.tolerance} as={(x) => plain(x, 4)} /> of the run&rsquo;s (largest
        gap <Num value={r.largest_check_gap} as={scientific} />
        ). Deleting the words in each recomputed order gave every score within the same tolerance
        (largest gap <Num value={r.largest_replay_gap} as={scientific} />
        ).
      </p>
    </div>
  );
}

function Explanations({
  text,
  byModel,
  data,
  name,
}: {
  text: string;
  byModel: Map<string, ExplanationItem>;
  data: SiteData;
  name: Namer;
}) {
  const models = data.explore.explanations.models.filter((m) => byModel.has(m));
  const [model, setModel] = useState(
    models.includes(data.default_model) ? data.default_model : (models[0] ?? '')
  );
  const item = byModel.get(model);
  const methods = byKey(data.results.faithfulness.methods);
  return (
    <details className="explain">
      <summary>Show the explanations</summary>
      <label className="field">
        <span>Model</span>
        <select className="select" value={model} onChange={(e) => setModel(e.target.value)}>
          {models.map((m) => (
            <option key={m} value={m}>
              {name(m)}
            </option>
          ))}
        </select>
      </label>
      {item ? (
        <>
          <p className="explain__label">
            {name(item.model)} predicted <SentimentLabel label={item.label} />. The explanations
            weigh each word&rsquo;s part in that label&rsquo;s probability.
          </p>
          {item.weights ? <WeightLegend label={item.label} /> : null}
          <ul className="explain__methods">
            {data.explore.explanations.methods.map((key) => {
              const m = methods(key);
              const weights = item.weights?.[key];
              const score = item.comprehensiveness[key];
              return (
                <li key={key}>
                  <h4>
                    {m.title}
                    {m.approximation ? <Tag>Approximation</Tag> : null}
                  </h4>
                  {weights ? (
                    <>
                      <WordWeights text={text} words={item.words} weights={weights} />
                      <StrongestWords words={item.words} weights={weights} />
                    </>
                  ) : (
                    <p className="notes">
                      No highlights: the recomputed weights of this headline did not pass their
                      check (ADR-069).
                    </p>
                  )}
                  <p className="explain__score">
                    Normalized comprehensiveness {score === undefined ? '—' : <Num value={score} />}
                  </p>
                </li>
              );
            })}
          </ul>
          <p className="notes">
            {item.bounds === 'exact'
              ? 'Its bounds are exact.'
              : 'Its bounds come from a beam search and are unverified (ADR-063).'}
          </p>
        </>
      ) : null}
    </details>
  );
}

function Credits({ datasets }: { datasets: SiteDataset[] }) {
  return (
    <section className="section" aria-labelledby="credits-title" id="credits">
      <h2 id="credits-title" className="section__title">
        The data and its licences
      </h2>
      {datasets.map((d) => (
        <div key={d.key} className="credit">
          <h3>
            <DataText>{d.name}</DataText>
          </h3>
          <p>
            <DataText>{d.citation}</DataText>
          </p>
          {d.subset ? (
            <p>
              Used here: <DataText>{d.subset}</DataText>.
            </p>
          ) : null}
          {d.text_owner ? (
            <p>
              The headlines are <DataText>{d.text_owner}</DataText>
              {d.text_owner.endsWith('s') ? '’' : '’s'} text, published with their labels by the
              dataset&rsquo;s authors.
            </p>
          ) : null}
          <p>
            Source:{' '}
            <a href={d.source_url}>
              <DataText>{d.source_url}</DataText>
            </a>
            . Licence:{' '}
            {d.licence_url ? (
              <a href={d.licence_url}>
                <DataText>{d.licence}</DataText>
              </a>
            ) : (
              <DataText>{d.licence}</DataText>
            )}
            .
          </p>
          {d.licence_notice ? (
            <details className="more">
              <summary>The licence notice</summary>
              <pre className="licence">
                <DataText>{d.licence_notice}</DataText>
              </pre>
            </details>
          ) : null}
        </div>
      ))}
    </section>
  );
}
