import { useState } from 'react';
import { DataText, Num } from '../components/Num';
import { Cell, Count, Estimate, Kind, Level, ResultTable, Tag } from '../components/ResultCells';
import type { DomainGapRow, FaithfulnessComparison, SiteData } from '../data/siteData';
import { count, percent } from '../lib/format';
import { byKey, modelNamer } from '../lib/site';

type Namer = (key: string) => string;

const SHORT_SET = 'financial_phrasebank_short';
const REPORT_URL =
  'https://github.com/Dhrupal-01/Sentiment-Analyzer/blob/main/docs/report/REPORT.md';

export default function ResultsPage({ data }: { data: SiteData }) {
  const name = modelNamer(data);
  return (
    <div className="page">
      <header className="page-head">
        <h1>Results</h1>
        <p>
          Do sentiment models, and the explanations they give, still hold up on Indian financial
          headlines? The study scored each model on the Financial PhraseBank and on SEntFiN, a set
          of Indian financial news headlines, and measured how faithful three explanation methods
          are to the models.
        </p>
        <p className="page-head__note">
          Every number here is read from the study&rsquo;s reports, through a file that a script
          generates from them. Models are ordered by macro-F1 on SEntFiN single test, and{' '}
          {name(data.default_model)}, the model of Try a headline, is marked as the default.
        </p>
      </header>
      <DomainGap data={data} name={name} />
      <SentfinComparisons data={data} name={name} />
      <Decisions data={data} name={name} />
      <Faithfulness data={data} name={name} />
      <Limits data={data} />
    </div>
  );
}

function ModelCell({ id, name, defaultModel }: { id: string; name: Namer; defaultModel: string }) {
  return (
    <Cell label="Model" head>
      {name(id)}
      {id === defaultModel ? <Tag>Default model</Tag> : null}
    </Cell>
  );
}

function PhraseBankScore({ row }: { row: DomainGapRow }) {
  if (row.phrasebank_status === 'not_scored') return <span className="muted">—</span>;
  if (row.phrasebank_status === 'not_run' || !row.phrasebank) return <span>not run</span>;
  const s = row.phrasebank;
  return (
    <>
      <Estimate value={s.macro_f1} low={s.ci_low} high={s.ci_high} />
      {row.phrasebank_status === 'contaminated' ? <Tag>Contaminated</Tag> : null}
    </>
  );
}

function Drop({ row }: { row: DomainGapRow }) {
  if (row.drop_status === 'reported' && row.drop) {
    const d = row.drop;
    return (
      <>
        <Estimate value={d.difference} low={d.ci_low} high={d.ci_high} difference />
        <Kind kind={d.kind} />
      </>
    );
  }
  if (row.drop_status === 'not_reported') return <span>not reported</span>;
  if (row.drop_status === 'not_run') return <span>not run</span>;
  return <span className="muted">—</span>;
}

function DomainGap({ data, name }: { data: SiteData; name: Namer }) {
  const gap = data.results.domain_gap;
  const defaultModel = data.default_model;
  const training = new Map(data.models.map((m) => [m.id, m.training]));
  const fpb = `Financial PhraseBank test (N=${count(gap.phrasebank_items)})`;
  const sentfin = `SEntFiN single test (N=${count(gap.sentfin_items)})`;
  const drop = `Drop, PhraseBank − SEntFiN [${percent(gap.drop_confidence, 0)} CI]`;
  const main = gap.rows.filter((r) => r.drop?.kind === 'main').map((r) => name(r.model));
  const notReported = gap.rows.filter((r) => r.drop_status === 'not_reported');
  const seeded = gap.rows.find((r) => r.seeds);
  const head = [
    'Model',
    'Training',
    <>
      Financial PhraseBank test (N=
      <Count value={gap.phrasebank_items} />)
    </>,
    <>
      SEntFiN single test (N=
      <Count value={gap.sentfin_items} />)
    </>,
    <>
      Drop, PhraseBank − SEntFiN [<Level value={gap.drop_confidence} /> CI]
    </>,
  ];
  return (
    <section className="section" aria-labelledby="table-1">
      <h2 id="table-1" className="section__title">
        Result table 1: the domain gap
      </h2>
      <p className="section__note">
        Macro-F1 on each test set: the mean of the three labels&rsquo; F1 scores, so a model cannot
        score well by predicting the most common label.
      </p>
      <div className="panel">
        <ResultTable caption="Result table 1" head={head}>
          {gap.rows.map((row) => (
            <tr key={row.model} data-default={row.model === defaultModel || undefined}>
              <ModelCell id={row.model} name={name} defaultModel={defaultModel} />
              <Cell label="Training">{training.get(row.model) ?? 'Unknown training'}</Cell>
              <Cell label={fpb}>
                <PhraseBankScore row={row} />
              </Cell>
              <Cell label={sentfin}>
                {row.sentfin ? (
                  <Estimate
                    value={row.sentfin.macro_f1}
                    low={row.sentfin.ci_low}
                    high={row.sentfin.ci_high}
                  />
                ) : (
                  <span>not run</span>
                )}
                {row.seeds ? <Seeds seeds={row.seeds} /> : null}
              </Cell>
              <Cell label={drop}>
                <Drop row={row} />
              </Cell>
            </tr>
          ))}
        </ResultTable>
      </div>
      <div className="notes">
        <p>
          Brackets give each score&rsquo;s bootstrap interval. The drop is the PhraseBank score
          minus the SEntFiN score. Its <Level value={gap.drop_confidence} /> interval comes from{' '}
          <Count value={gap.drop_resamples} /> resamples that draw each test set on its own (seed{' '}
          <Num value={gap.drop_seed} as={String} />
          ), because the two sets hold different sentences (ADR-049).
        </p>
        <p>
          The drop of {main.join(', ')} is the main result, fixed in ADR-049 before any SEntFiN run.
          The other drops are exploratory.
        </p>
        {notReported.map((r) => (
          <p key={r.model}>
            {name(r.model)}: its drop is not reported, because it was{' '}
            <DataText>{r.drop_reason ?? ''}</DataText>. On SEntFiN it is scored like the other
            models.
          </p>
        ))}
        <p>
          Models trained on SEntFiN are scored on SEntFiN only, so they have no PhraseBank score and
          no drop.
        </p>
        {seeded?.seeds ? (
          <p>
            {name(seeded.model)} is seed <Num value={seeded.seeds.best_seed} as={String} /> of its
            seeds, chosen on SEntFiN validation macro-F1; SEntFiN test played no part in the choice.
            Under its score is the mean ± standard deviation of the SEntFiN single test macro-F1 of
            all its seeds.
          </p>
        ) : null}
      </div>
    </section>
  );
}

function Seeds({ seeds }: { seeds: NonNullable<DomainGapRow['seeds']> }) {
  return (
    <span className="estimate__extra">
      Seeds{' '}
      {seeds.seeds.map((s, i) => (
        <span key={s}>
          {i > 0 ? ', ' : ''}
          <Num value={s} as={String} />
        </span>
      ))}
      : <Num value={seeds.mean} /> ± <Num value={seeds.std} />
    </span>
  );
}

function SentfinComparisons({ data, name }: { data: SiteData; name: Namer }) {
  const c = data.results.sentfin_comparisons;
  const contaminated = data.results.domain_gap.rows
    .filter((r) => r.phrasebank_status === 'contaminated')
    .map((r) => name(r.model));
  const many = contaminated.length > 1;
  const label = `Difference [${percent(c.confidence, 0)} CI]`;
  const table = (kind: 'main' | 'exploratory') => (
    <ResultTable
      caption={`${kind === 'main' ? 'Main' : 'Exploratory'} comparisons on SEntFiN single test`}
      head={[
        'Comparison',
        'Macro-F1 of the first',
        'Macro-F1 of the second',
        <>
          Difference [<Level value={c.confidence} /> CI]
        </>,
      ]}
    >
      {c.items
        .filter((i) => i.kind === kind)
        .map((i) => (
          <tr key={`${i.a}-${i.b}`}>
            <Cell label="Comparison" head>
              {name(i.a)} − {name(i.b)}
            </Cell>
            <Cell label="Macro-F1 of the first">
              <Num value={i.macro_f1_a} />
            </Cell>
            <Cell label="Macro-F1 of the second">
              <Num value={i.macro_f1_b} />
            </Cell>
            <Cell label={label}>
              <Estimate value={i.difference} low={i.ci_low} high={i.ci_high} difference />
            </Cell>
          </tr>
        ))}
    </ResultTable>
  );
  return (
    <section className="section" aria-labelledby="comparisons">
      <h2 id="comparisons" className="section__title">
        Paired comparisons on SEntFiN single test
      </h2>
      <p className="section__note">
        Each difference is paired by headline, with a <Level value={c.confidence} /> interval from{' '}
        <Count value={c.resamples} /> resamples (seed <Num value={c.seed} as={String} />
        ). The main comparisons were fixed in ADR-049 before any SEntFiN run.
        {contaminated.length > 0
          ? ` ${contaminated.join(' and ')} ${many ? 'are' : 'is'} contaminated on the ` +
            `Financial PhraseBank only, so on SEntFiN ${many ? 'they are' : 'it is'} compared.`
          : null}
      </p>
      <h3 className="subhead">
        Main comparisons <Kind kind="main" />
      </h3>
      <div className="panel">{table('main')}</div>
      <details className="more">
        <summary>
          Exploratory comparisons <Kind kind="exploratory" />
        </summary>
        <div className="panel">{table('exploratory')}</div>
      </details>
    </section>
  );
}

function Decisions({ data, name }: { data: SiteData; name: Namer }) {
  const d = data.results.decisions;
  const labels = d.sets.map(
    (s) => `${s.title} (${count(s.headlines)} headlines, ${count(s.decisions)} decisions)`
  );
  const head = [
    'Model',
    ...d.sets.map((s) => (
      <>
        <DataText>{s.title}</DataText> (<Count value={s.headlines} /> headlines,{' '}
        <Count value={s.decisions} /> decisions)
      </>
    )),
  ];
  const models = data.models.map((m) => m.id).filter((id) => d.sets.some((s) => s.models[id]));
  return (
    <section className="section" aria-labelledby="table-2">
      <h2 id="table-2" className="section__title">
        Result table 2: headlines that name several companies <Kind kind="exploratory" />
      </h2>
      <p className="section__note">
        Accuracy per company decision: each company&rsquo;s label is one decision, and a
        headline&rsquo;s label is right for the companies that have it. Agree holds headlines whose
        companies share one label; Mixed, those whose companies&rsquo; labels differ.
      </p>
      <div className="panel">
        <ResultTable caption="Result table 2" head={head}>
          <tr className="rtable__ceiling">
            <Cell label="Model" head>
              Ceiling: best one-label model
            </Cell>
            {d.sets.map((s, i) => (
              <Cell key={s.key} label={labels[i] ?? s.title}>
                <Num value={s.ceiling} />
              </Cell>
            ))}
          </tr>
          {models.map((id) => (
            <tr key={id} data-default={id === data.default_model || undefined}>
              <ModelCell id={id} name={name} defaultModel={data.default_model} />
              {d.sets.map((s, i) => {
                const v = s.models[id];
                return (
                  <Cell key={s.key} label={labels[i] ?? s.title}>
                    {v ? (
                      <Estimate value={v.accuracy} low={v.ci_low} high={v.ci_high} />
                    ) : (
                      'not run'
                    )}
                  </Cell>
                );
              })}
            </tr>
          ))}
        </ResultTable>
      </div>
      <div className="notes">
        <p>
          The ceiling is the share of decisions that the best single label for each headline gets
          right; no model that gives one label per headline can score higher.
        </p>
        <p>
          <Level value={d.confidence} /> intervals from <Count value={d.resamples} /> bootstrap
          resamples of whole headlines (seed <Num value={d.seed} as={String} />
          ), because the decisions of one headline share its label. The last column holds the mixed
          headlines whose companies include both a positive and a negative label; it is part of the
          mixed column, so its interval rests on fewer headlines.
        </p>
        <p>All results in this table are exploratory (ADR-049).</p>
      </div>
    </section>
  );
}

/** The main comparisons of ADR-052 in their order, each with its number. */
function mainComparisons(
  comparisons: FaithfulnessComparison[]
): (FaithfulnessComparison & { id: number })[] {
  return comparisons
    .filter((c) => c.kind === 'main')
    .map((c) => {
      if (c.id === null) throw new Error('A main comparison in the site data has no number.');
      return { ...c, id: c.id };
    })
    .sort((a, b) => a.id - b.id);
}

function Faithfulness({ data, name }: { data: SiteData; name: Namer }) {
  const f = data.results.faithfulness;
  const set = byKey(f.sets);
  const method = byKey(f.methods);
  const [model, setModel] = useState(
    f.models.includes(data.default_model) ? data.default_model : (f.models[0] ?? '')
  );
  const main = mainComparisons(f.comparisons);
  const exact = f.comparisons.filter((c) => c.type === 'sets_exact_bounds');
  // The method pairs in the order of the main comparisons, then the sets in their order.
  const pairOrder = main.filter((c) => c.type === 'methods').map((c) => `${c.a}|${c.b}`);
  const setOrder = f.sets.map((s) => s.key);
  const pairs = f.comparisons
    .filter((c) => c.type === 'methods' && c.kind === 'exploratory' && c.model === model)
    .sort(
      (x, y) =>
        pairOrder.indexOf(`${x.a}|${x.b}`) - pairOrder.indexOf(`${y.a}|${y.b}`) ||
        setOrder.indexOf(x.set ?? '') - setOrder.indexOf(y.set ?? '')
    );
  const what = (c: FaithfulnessComparison) =>
    c.type === 'methods' ? (
      <>
        {method(c.a).title} − {method(c.b).title}, <DataText>{set(c.set ?? '').title}</DataText>
      </>
    ) : (
      <>
        {method(c.method ?? '').title}: <DataText>{set(c.a).title}</DataText> −{' '}
        <DataText>{set(c.b).title}</DataText>
      </>
    );
  const diffLabel = `Difference [${percent(f.comparison_confidence, 0)} CI]`;
  const comparisonTable = (rows: FaithfulnessComparison[], caption: string) => (
    <ResultTable
      caption={caption}
      head={[
        'Comparison',
        'Model',
        <>
          Difference [<Level value={f.comparison_confidence} /> CI]
        </>,
        'CI excludes zero',
      ]}
    >
      {rows.map((c) => (
        <tr key={`${c.type}-${c.model}-${c.a}-${c.b}-${c.method ?? c.set ?? ''}`}>
          <Cell label="Comparison" head>
            {c.id !== null ? (
              <>
                <Num value={c.id} as={String} />.{' '}
              </>
            ) : null}
            {what(c)}
          </Cell>
          <Cell label="Model">{name(c.model)}</Cell>
          <Cell label={diffLabel}>
            <Estimate value={c.mean} low={c.ci_low} high={c.ci_high} difference />
          </Cell>
          <Cell label="CI excludes zero">{c.ci_excludes_zero ? 'yes' : 'no'}</Cell>
        </tr>
      ))}
    </ResultTable>
  );
  const setMains = main.filter((c) => c.type === 'sets');
  const scoreLabel = (title: string) => `${title} [${percent(f.confidence, 0)} CI]`;
  return (
    <section className="section" aria-labelledby="table-3">
      <h2 id="table-3" className="section__title">
        Table 3: how faithful the explanations are
      </h2>
      <p className="section__note">
        Normalized comprehensiveness by deletion of words. The words of a headline are deleted in
        the order an explanation ranks them, and the probability of the label the model predicted
        for the whole headline is scored after each deletion. The area of that fall is normalized so
        that zero is the worst deletion order for that headline and model, and one the best.
      </p>

      <h3 className="subhead">
        The main comparisons, fixed in ADR-052 <Kind kind="main" />
      </h3>
      <div className="panel">{comparisonTable(main, 'The main comparisons of ADR-052')}</div>
      <div className="notes">
        <p>
          Fixed in ADR-052 before any run. Differences are paired by headline, with intervals from{' '}
          <Count value={f.comparison_resamples} /> resamples; comparisons{' '}
          {setMains.map((c, i) => (
            <span key={c.id}>
              {i > 0 ? ', ' : ''}
              <Num value={c.id} as={String} />
            </span>
          ))}{' '}
          resample the two sets on their own.
        </p>
      </div>

      <h3 className="subhead">Scores by model, method and set</h3>
      <label className="field">
        <span>Model</span>
        <select className="select" value={model} onChange={(e) => setModel(e.target.value)}>
          {f.models.map((m) => (
            <option key={m} value={m}>
              {name(m)}
            </option>
          ))}
        </select>
      </label>
      <div className="panel">
        <ResultTable
          caption={`Normalized comprehensiveness of ${name(model)}`}
          head={[
            'Method',
            ...f.sets.map((s) => (
              <>
                <DataText>{s.title}</DataText> (<Count value={s.headlines} /> headlines)
              </>
            )),
          ]}
        >
          {f.methods.map((m) => (
            <tr key={m.key}>
              <Cell label="Method" head>
                {m.title}
                {m.approximation ? <Tag>Approximation</Tag> : null}
              </Cell>
              {f.sets.map((s) => {
                const score = f.scores.find(
                  (x) => x.model === model && x.method === m.key && x.set === s.key
                );
                return (
                  <Cell key={s.key} label={scoreLabel(s.title)}>
                    {score ? (
                      <Estimate value={score.mean} low={score.ci_low} high={score.ci_high} />
                    ) : (
                      '—'
                    )}
                  </Cell>
                );
              })}
            </tr>
          ))}
        </ResultTable>
      </div>
      <div className="notes">
        <p>
          The mean over headlines, with a <Level value={f.confidence} /> CI from{' '}
          <Count value={f.resamples} /> bootstrap resamples of headlines, from a fixed sample of{' '}
          <Count value={f.sample_size} /> headlines per test set (seed{' '}
          <Num value={f.sample_seed} as={String} />
          ). <DataText>{set(SHORT_SET).title}</DataText> is part of the PhraseBank test sample; the
          PhraseBank test column weights the short and the long sentences by their share of the
          whole split (ADR-057). Random orders delete the words in random orders, as a baseline.
          Each explainer explains the probability of the label predicted for the whole headline.
        </p>
        {f.methods
          .filter((m) => m.approximation)
          .map((m) => (
            <p key={m.key}>
              {m.title} is an approximation: <DataText>{m.approximation ?? ''}</DataText>.
            </p>
          ))}
        <p>
          Bounds: exact on headlines of <Count value={f.exact_bounds_words} /> words or fewer; above
          that, those of a beam search of width <Count value={f.beam_size} />, moved out to every
          order scored for the headline, and unverified (ADR-063).
        </p>
      </div>

      <h3 className="subhead">
        Exploratory results <Kind kind="exploratory" />
      </h3>
      <details className="more">
        <summary>Differences between methods, for {name(model)}</summary>
        <div className="panel">
          {comparisonTable(pairs, `Differences between methods for ${name(model)}`)}
        </div>
        <p className="notes">
          For {name('pooled').toLowerCase()}, the differences on SEntFiN single test are the main
          comparisons above, so they are not repeated here.
        </p>
      </details>
      <details className="more">
        <summary>The set comparisons on the headlines with exact bounds only</summary>
        <div className="panel">
          {comparisonTable(exact, 'The set comparisons on exact bounds only')}
        </div>
        <div className="panel">
          <ResultTable
            caption="Headlines with exact bounds"
            head={['Set', 'Headlines with exact bounds', 'Share of the set']}
          >
            {f.exact_bounds.map((e) => (
              <tr key={e.set}>
                <Cell label="Set" head>
                  <DataText>{set(e.set).title}</DataText>
                </Cell>
                <Cell label="Headlines with exact bounds">
                  <Count value={e.exact} /> of <Count value={e.headlines} />
                </Cell>
                <Cell label="Share of the set">
                  <Num value={e.share} as={(x) => percent(x)} />
                </Cell>
              </tr>
            ))}
          </ResultTable>
        </div>
        <p className="notes">
          The share weights the PhraseBank&rsquo;s short and long sentences by their share of the
          whole split, as Table 3 does (ADR-063).
        </p>
      </details>
    </section>
  );
}

function Limits({ data }: { data: SiteData }) {
  const f = data.results.faithfulness;
  return (
    <section className="section" aria-labelledby="limits">
      <h2 id="limits" className="section__title">
        Limits
      </h2>
      <ul className="limits">
        <li>
          Headlines were scored on their own, without the article, the company&rsquo;s accounts or
          the market around them.
        </li>
        <li>
          The project has no labels of its own: SEntFiN&rsquo;s labels come from its authors, and
          the PhraseBank&rsquo;s from its annotators. The synthetic headlines the project wrote to
          test its code appear in no result.
        </li>
        <li>
          The drop from the PhraseBank to SEntFiN mixes two changes: the headlines are new, and
          SEntFiN labels by different rules. Its labels describe a company, not the sentence, and a
          regulator or government body is labelled neutral by rule. The drop alone cannot separate
          the two.
        </li>
        <li>
          SEntFiN&rsquo;s headlines are older headlines from one outlet, The Economic Times. The
          results say nothing about newer headlines or other outlets (ADR-047).
        </li>
        <li>
          The public models&rsquo; training data is known only from their model cards. None of the
          cards mentions SEntFiN, which does not show that its headlines are absent.
        </li>
        <li>
          Occlusion and SHAP find a word&rsquo;s weight by deleting words, as the faithfulness
          measure does, while Integrated Gradients works from gradients. A higher score for
          occlusion or SHAP may come partly from this match.
        </li>
        <li>
          A headline with words deleted is not natural text, so a fall in probability may come from
          the broken text rather than from the meaning of the words that went.
        </li>
        <li>
          Bounds above <Count value={f.exact_bounds_words} /> words come from a beam search and are
          unverified (ADR-063).
        </li>
        <li>
          The faithfulness results come from a fixed sample of <Count value={f.sample_size} />{' '}
          headlines per set, not from the whole test sets (ADR-061).
        </li>
        <li>
          On headlines whose companies carry different labels, one label per headline limits any
          model: see the ceiling in Result table 2.
        </li>
      </ul>
      <p className="notes">
        The full report, with every check and the reasoning behind each decision, is in the
        repository: <a href={REPORT_URL}>docs/report/REPORT.md</a>.
      </p>
    </section>
  );
}
