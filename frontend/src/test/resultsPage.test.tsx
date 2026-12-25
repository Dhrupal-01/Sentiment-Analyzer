import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { interval, plain, signed } from '../lib/format';
import ResultsPage from '../pages/ResultsPage';
import { Num } from '../components/Num';
import { count } from '../lib/format';
import { modelNamer } from '../lib/site';
import { committedSiteData, fieldsShown, markFields, numbersIn, tracePage } from './numbers';

const data = committedSiteData();
const name = modelNamer(data);

function table(heading: RegExp): HTMLElement {
  const section = screen.getByRole('heading', { name: heading }).closest('section');
  if (!section) throw new Error(`no section for ${heading}`);
  return within(section).getAllByRole('table')[0] as HTMLElement;
}

/** The row whose header, without its tags, is text, or starts with it when prefix is set. */
function rowOf(t: HTMLElement, text: string, prefix = false): HTMLElement {
  const header = (r: HTMLElement) => {
    const th = r.querySelector('th[scope="row"]')?.cloneNode(true) as HTMLElement | undefined;
    th?.querySelectorAll('.tag').forEach((tag) => tag.remove());
    return th?.textContent?.trim() ?? '';
  };
  const rows = within(t)
    .getAllByRole('row')
    .filter((r) => (prefix ? header(r).startsWith(text) : header(r) === text));
  if (rows.length !== 1) throw new Error(`${rows.length} rows for ${text}`);
  return rows[0] as HTMLElement;
}

describe('the number test', () => {
  it('finds the numbers a reader sees, and no number inside a name', () => {
    expect(numbersIn('macro-F1 0.897 [0.879, 0.915] (N=1,190), ADR-049, int8, −0.021')).toEqual([
      '0.897',
      '0.879',
      '0.915',
      '1,190',
      '−0.021',
    ]);
    expect(numbersIn('Seeds 42, 43, 44: 0.890 ± 0.011')).toEqual([
      '42',
      '43',
      '44',
      '0.890',
      '0.011',
    ]);
  });

  it('catches a typed number, a value not in the data and a value shown wrong', () => {
    const { container } = render(
      <p>
        Macro-F1 0.123 on <Num value={342} as={count} /> sentences, <Num value={0.1234} />,{' '}
        <span data-n="0.8968">0.900</span>
      </p>
    );
    expect(tracePage(container, data)).toEqual([
      '0.123: 0.1234 is not a value of the site data',
      '0.900 does not show 0.8968',
      '0.123 is typed, not data',
    ]);
  });
});

describe('the Results page', () => {
  it('shows no number that the site data does not hold', async () => {
    const { container } = render(<ResultsPage data={data} />);
    // Open everything a visitor can open, and every model of Table 3.
    container.querySelectorAll('details').forEach((d) => (d.open = true));
    expect(tracePage(container, data)).toEqual([]);
    const select = screen.getByRole('combobox', { name: 'Model' });
    for (const model of data.results.faithfulness.models) {
      await userEvent.selectOptions(select, model);
      expect(tracePage(container, data)).toEqual([]);
    }
  });

  it('orders result table 1 by SEntFiN macro-F1 and marks the default model', () => {
    render(<ResultsPage data={data} />);
    const rows = within(table(/Result table 1/)).getAllByRole('rowheader');
    expect(rows.map((r) => r.textContent?.replace('Default model', ''))).toEqual(
      data.models.map((m) => m.name)
    );
    const f1 = data.results.domain_gap.rows.map((r) => r.sentfin?.macro_f1 ?? -1);
    expect(f1).toEqual([...f1].sort((a, b) => b - a));
    expect(rows[0]).toHaveTextContent('Default model');
    expect(data.models[0]?.id).toBe(data.default_model);
  });

  it('writes each score with its own interval', () => {
    render(<ResultsPage data={data} />);
    const t = table(/Result table 1/);
    for (const r of data.results.domain_gap.rows) {
      const row = rowOf(t, name(r.model));
      const s = r.sentfin;
      if (!s) throw new Error('every model has a SEntFiN score');
      expect(row).toHaveTextContent(`${plain(s.macro_f1)} ${interval(s.ci_low, s.ci_high)}`);
      if (r.drop) {
        const d = r.drop;
        expect(row).toHaveTextContent(
          `${signed(d.difference)} ${interval(d.ci_low, d.ci_high, 3, true)}`
        );
        expect(row).toHaveTextContent(d.kind === 'main' ? 'Main' : 'Exploratory');
      }
    }
  });

  it('marks FinBERT contaminated on the PhraseBank, without a drop', () => {
    render(<ResultsPage data={data} />);
    const row = rowOf(table(/Result table 1/), name('finbert'));
    expect(row).toHaveTextContent('Contaminated');
    expect(row).toHaveTextContent('not reported');
  });

  it('names the models contaminated on the PhraseBank from the data, in the comparisons', () => {
    const changed = structuredClone(data);
    for (const r of changed.results.domain_gap.rows) {
      if (r.phrasebank_status === 'contaminated') r.phrasebank_status = 'scored';
      if (r.model === 'roberta') r.phrasebank_status = 'contaminated';
    }
    render(<ResultsPage data={changed} />);
    const note = screen.getByText(/contaminated on the Financial PhraseBank only/);
    expect(note).toHaveTextContent(`${name('roberta')} is contaminated`);
    expect(note).not.toHaveTextContent(name('finbert'));
  });

  it('says nothing of contamination in the comparisons when no model is contaminated', () => {
    const changed = structuredClone(data);
    for (const r of changed.results.domain_gap.rows) {
      if (r.phrasebank_status === 'contaminated') r.phrasebank_status = 'scored';
    }
    render(<ResultsPage data={changed} />);
    expect(screen.queryByText(/contaminated on the Financial PhraseBank only/)).toBeNull();
  });

  it('keeps the main comparisons apart from the exploratory ones', () => {
    const { container } = render(<ResultsPage data={data} />);
    const section = screen.getByRole('heading', { name: /Paired comparisons/ }).closest('section');
    if (!section) throw new Error('no comparisons section');
    const [main, exploratory] = within(section).getAllByRole('table') as HTMLElement[];
    const items = data.results.sentfin_comparisons.items;
    expect(within(main as HTMLElement).getAllByRole('rowheader')).toHaveLength(
      items.filter((i) => i.kind === 'main').length
    );
    expect(within(exploratory as HTMLElement).getAllByRole('rowheader')).toHaveLength(
      items.filter((i) => i.kind === 'exploratory').length
    );
    expect(exploratory?.closest('details')).not.toBeNull();
    expect(main?.closest('details')).toBeNull();
    expect(container).toBeTruthy();
  });

  it('lists the six main faithfulness comparisons in their order, apart', () => {
    render(<ResultsPage data={data} />);
    const t = screen.getByRole('table', { name: 'The main comparisons of ADR-052' });
    const ids = within(t)
      .getAllByRole('rowheader')
      .map((r) => Number(r.textContent?.split('.')[0]));
    expect(ids).toEqual([1, 2, 3, 4, 5, 6]);
    for (const c of data.results.faithfulness.comparisons.filter((x) => x.kind === 'main')) {
      const row = rowOf(t, `${c.id}.`, true);
      expect(row).toHaveTextContent(`${signed(c.mean)} ${interval(c.ci_low, c.ci_high, 3, true)}`);
      expect(row).toHaveTextContent(c.ci_excludes_zero ? 'yes' : 'no');
    }
  });

  it('labels SHAP and Integrated Gradients as approximations, with the reason', () => {
    render(<ResultsPage data={data} />);
    const t = screen.getByRole('table', { name: /Normalized comprehensiveness of/ });
    for (const m of data.results.faithfulness.methods) {
      const row = rowOf(t, m.title);
      if (m.approximation) {
        expect(row).toHaveTextContent('Approximation');
        expect(document.body).toHaveTextContent(
          `${m.title} is an approximation: ${m.approximation}.`
        );
      } else {
        expect(row).not.toHaveTextContent('Approximation');
      }
    }
  });

  it('shows the scores of the model chosen for Table 3, the default first', async () => {
    render(<ResultsPage data={data} />);
    const f = data.results.faithfulness;
    const select = screen.getByRole('combobox', { name: 'Model' });
    expect(select).toHaveValue(data.default_model);
    await userEvent.selectOptions(select, 'pooled');
    const t = screen.getByRole('table', {
      name: `Normalized comprehensiveness of ${f.pooled_title}`,
    });
    const shap = f.scores.find(
      (s) => s.model === 'pooled' && s.method === 'shap' && s.set === 'sentfin_single_test'
    );
    if (!shap) throw new Error('no pooled SHAP score');
    expect(rowOf(t, 'SHAP')).toHaveTextContent(
      `${plain(shap.mean)} ${interval(shap.ci_low, shap.ci_high)}`
    );
  });

  it('says for each difference between methods whether its interval excludes zero', async () => {
    render(<ResultsPage data={data} />);
    const f = data.results.faithfulness;
    const select = screen.getByRole('combobox', { name: 'Model' });
    const titles = new Map(f.methods.map((m) => [m.key, m.title]));
    const sets = new Map(f.sets.map((x) => [x.key, x.title]));
    let checked = 0;
    for (const model of f.models) {
      await userEvent.selectOptions(select, model);
      const t = screen.getByRole('table', {
        name: `Differences between methods for ${name(model)}`,
      });
      for (const c of f.comparisons.filter(
        (x) => x.type === 'methods' && x.kind === 'exploratory' && x.model === model
      )) {
        const what = `${titles.get(c.a)} − ${titles.get(c.b)}, ${sets.get(c.set ?? '')}`;
        const cells = within(rowOf(t, what)).getAllByRole('cell');
        expect(cells[cells.length - 1]).toHaveTextContent(c.ci_excludes_zero ? 'yes' : 'no');
        checked += 1;
      }
    }
    // Some of these intervals include zero, so the test sees both answers.
    expect(f.comparisons.some((c) => !c.ci_excludes_zero && c.kind === 'exploratory')).toBe(true);
    expect(checked).toBeGreaterThan(0);
  });

  it('opens Table 3 on the default model wherever it stands in the list', () => {
    const f = data.results.faithfulness;
    const moved = {
      ...data,
      results: { ...data.results, faithfulness: { ...f, models: [...f.models].reverse() } },
    };
    render(<ResultsPage data={moved} />);
    expect(screen.getByRole('combobox', { name: 'Model' })).toHaveValue(data.default_model);
  });
});

describe('a broken site data file', () => {
  it('stops at a main comparison without its number, rather than show one', () => {
    const broken = structuredClone(data);
    const c = broken.results.faithfulness.comparisons.find(
      (x) => x.kind === 'main' && x.type === 'sets'
    );
    if (!c) throw new Error('no main comparison of sets');
    c.id = null;
    vi.spyOn(console, 'error').mockImplementation(() => {});
    expect(() => render(<ResultsPage data={broken} />)).toThrow(
      'A main comparison in the site data has no number.'
    );
  });
});

describe('the field of each number on the Results page', () => {
  it('shows every number from its own field, and none typed', async () => {
    const { data: marked, fieldOf } = markFields(data);
    const { container } = render(<ResultsPage data={marked} />);
    container.querySelectorAll('details').forEach((d) => (d.open = true));
    const fields = fieldsShown(container, fieldOf);
    const table3 = screen.getByRole('heading', { name: /^Table 3/ }).closest('section');
    if (!table3) throw new Error('no Table 3');
    const select = screen.getByRole('combobox', { name: 'Model' });
    for (const model of marked.results.faithfulness.models) {
      await userEvent.selectOptions(select, model);
      fields.push(`(Table 3 for ${model})`, ...fieldsShown(table3, fieldOf));
    }
    expect(fields.filter((f) => f.includes('TYPED'))).toEqual([]);
    // Moving a number to another field, or typing one, changes this list.
    await expect(fields.join('\n') + '\n').toMatchFileSnapshot('fields/results.txt');
  });
});
