import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { segments } from '../components/WordWeights';
import type { SiteData } from '../data/siteData';
import { plain, signed } from '../lib/format';
import { modelNamer } from '../lib/site';
import ExplorePage from '../pages/ExplorePage';
import { committedSiteData, fieldsShown, markFields, tracePage } from './numbers';

const data = committedSiteData();
const name = modelNamer(data);
const explained = data.explore.explanations;

async function firstExplained() {
  await userEvent.click(screen.getByRole('checkbox', { name: 'Only headlines with explanations' }));
  const item = document.querySelector('.item') as HTMLElement;
  await userEvent.click(within(item).getByText('Show the explanations'));
  return item;
}

describe('segments', () => {
  it('keeps the text between the words when the tokenizer gives the same words', () => {
    expect(segments('Gold  trades, flat', ['Gold', 'trades', ',', 'flat'])).toEqual([
      { text: 'Gold', word: 0 },
      { text: ' ', word: null },
      { text: 'trades', word: 1 },
      { text: ',', word: 2 },
      { text: ' ', word: null },
      { text: 'flat', word: 3 },
    ]);
  });

  it('shows the words alone when the text splits differently', () => {
    expect(segments('Gold trades', ['Gold', 'trade'])).toEqual([
      { text: 'Gold', word: 0 },
      { text: ' ', word: null },
      { text: 'trade', word: 1 },
    ]);
  });

  it('splits every explained headline into exactly its explained words', () => {
    const texts = new Map(data.explore.sets[0]?.items.map((i) => [i.id, i.text]));
    for (const e of explained.items) {
      const words = segments(texts.get(e.id) ?? '', e.words).filter((s) => s.word !== null);
      expect(words.map((s) => s.text)).toEqual(e.words);
    }
  });
});

describe('the Explore page', () => {
  it('shows no number that the site data does not hold', async () => {
    const { container } = render(<ExplorePage data={data} />);
    await firstExplained();
    container.querySelectorAll('details').forEach((d) => (d.open = true));
    expect(tracePage(container, data)).toEqual([]);
    await userEvent.selectOptions(
      screen.getByRole('combobox', { name: 'Test set' }),
      data.explore.sets[1]?.key ?? ''
    );
    expect(tracePage(container, data)).toEqual([]);
  });

  it('gives each headline its label and every model its own label', () => {
    render(<ExplorePage data={data} />);
    const set = data.explore.sets[0];
    if (!set) throw new Error('no set');
    const shown = document.querySelectorAll('.item');
    expect(shown.length).toBeGreaterThan(0);
    shown.forEach((node, k) => {
      const item = set.items[k];
      if (!item) throw new Error('more items shown than the set holds');
      const el = node as HTMLElement;
      expect(within(el).getByText(item.text)).toBeTruthy();
      const gold = el.querySelector('.item__gold .label');
      expect(gold?.getAttribute('data-label')).toBe(item.label);
      const preds = within(el).getByRole('list', { name: "Each model's label" });
      const rows = within(preds).getAllByRole('listitem');
      expect(rows.map((r) => r.querySelector('.preds__model')?.textContent)).toEqual(
        set.models.map(name)
      );
      rows.forEach((r, i) => {
        expect(r.querySelector('.label')?.getAttribute('data-label')).toBe(item.predictions[i]);
      });
    });
  });

  it('says that the highlighted words were recomputed, on the set they explain only', async () => {
    render(<ExplorePage data={data} />);
    const note = /^The highlighted words were recomputed \(ADR-069\)\./;
    expect(screen.getByText(note)).toBeTruthy();
    await userEvent.selectOptions(
      screen.getByRole('combobox', { name: 'Test set' }),
      data.explore.sets[1]?.key ?? ''
    );
    expect(screen.queryByText(note)).toBeNull();
  });

  it('lists the PhraseBank sentences with only the models scored on them', async () => {
    render(<ExplorePage data={data} />);
    const pb = data.explore.sets[1];
    if (!pb) throw new Error('no PhraseBank set');
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Test set' }), pb.key);
    const first = document.querySelector('.item') as HTMLElement;
    expect(within(first).getByText(pb.items[0]?.text ?? '')).toBeTruthy();
    const models = [...first.querySelectorAll('.preds__model')].map((m) => m.textContent);
    expect(models).toEqual(pb.models.map(name));
    expect(models).not.toContain(name('fine_tuned_sentfin'));
    expect(screen.getByText(/so its labels here are on its own training data/)).toBeTruthy();
  });

  it('shows the explanations of the default model, with the run’s scores', async () => {
    render(<ExplorePage data={data} />);
    const item = await firstExplained();
    const id = data.explore.sets[0]?.items.find((i) =>
      explained.items.some((e) => e.id === i.id)
    )?.id;
    const record = explained.items.find((e) => e.id === id && e.model === data.default_model);
    if (!record?.weights) throw new Error('no explanation of the default model');
    expect(within(item).getByRole('combobox', { name: 'Model' })).toHaveValue(data.default_model);
    const methods = within(item).getAllByRole('heading', { level: 4 });
    expect(methods.map((h) => h.textContent)).toEqual([
      'Occlusion',
      'Integrated GradientsApproximation',
      'SHAPApproximation',
    ]);
    for (const [k, key] of explained.methods.entries()) {
      const li = methods[k]?.closest('li') as HTMLElement;
      expect(li).toHaveTextContent(
        `Normalized comprehensiveness ${plain(record.comprehensiveness[key] ?? Number.NaN)}`
      );
      const words = [...li.querySelectorAll('.ww__word')];
      expect(words.map((w) => w.querySelector('[data-text]')?.textContent)).toEqual(record.words);
      expect(words.map((w) => w.querySelector('[data-n]')?.textContent)).toEqual(
        (record.weights[key] ?? []).map((w) => signed(w))
      );
    }
  });

  it('switches to the other model’s explanations', async () => {
    render(<ExplorePage data={data} />);
    const item = await firstExplained();
    const other = explained.models.find((m) => m !== data.default_model) ?? '';
    await userEvent.selectOptions(within(item).getByRole('combobox', { name: 'Model' }), other);
    expect(item).toHaveTextContent(`${name(other)} predicted`);
  });

  it('shows the scores without highlights when the weights failed their check', async () => {
    const failed: SiteData = {
      ...data,
      explore: {
        ...data.explore,
        explanations: {
          ...explained,
          items: explained.items.map((e) => ({ ...e, weights: null })),
        },
      },
    };
    render(<ExplorePage data={failed} />);
    const item = await firstExplained();
    expect(item.querySelectorAll('.ww__word')).toHaveLength(0);
    expect(within(item).getAllByText(/No highlights/)).toHaveLength(explained.methods.length);
    expect(within(item).getAllByText(/Normalized comprehensiveness/)).toHaveLength(
      explained.methods.length
    );
  });

  it('finds headlines by their text', async () => {
    render(<ExplorePage data={data} />);
    const target = data.explore.sets[0]?.items[57];
    if (!target) throw new Error('no item');
    await userEvent.type(screen.getByRole('searchbox'), target.text);
    expect(document.querySelectorAll('.item').length).toBeGreaterThan(0);
    document.querySelectorAll('.item__text').forEach((t) => {
      expect(t.textContent?.toLowerCase()).toContain(target.text.toLowerCase());
    });
  });

  it('credits both datasets with their licences and says whose text the headlines are', () => {
    render(<ExplorePage data={data} />);
    const credits = screen.getByRole('region', { name: 'The data and its licences' });
    for (const d of data.datasets) {
      expect(credits).toHaveTextContent(d.citation);
      expect(credits).toHaveTextContent(d.licence);
      if (d.licence_notice)
        expect(credits.querySelector('pre')?.textContent).toBe(d.licence_notice);
      if (d.licence_url)
        expect(within(credits).getByRole('link', { name: d.licence })).toHaveAttribute(
          'href',
          d.licence_url
        );
    }
    expect(credits).toHaveTextContent('The headlines are The Economic Times’ text');
  });

  it('opens the explanations on the default model wherever it stands in the list', async () => {
    const moved: SiteData = {
      ...data,
      explore: {
        ...data.explore,
        explanations: { ...explained, models: [...explained.models].reverse() },
      },
    };
    render(<ExplorePage data={moved} />);
    const item = await firstExplained();
    expect(within(item).getByRole('combobox', { name: 'Model' })).toHaveValue(data.default_model);
  });
});

describe('the field of each number on the Explore page', () => {
  it('shows every number from its own field, and none typed', async () => {
    const { data: marked, fieldOf } = markFields(data);
    const { container } = render(<ExplorePage data={marked} />);
    await firstExplained();
    container.querySelectorAll('details').forEach((d) => (d.open = true));
    const fields = fieldsShown(container, fieldOf);
    await userEvent.selectOptions(
      screen.getByRole('combobox', { name: 'Test set' }),
      marked.explore.sets[1]?.key ?? ''
    );
    fields.push(`(set ${marked.explore.sets[1]?.key})`, ...fieldsShown(container, fieldOf));
    expect(fields.filter((f) => f.includes('TYPED'))).toEqual([]);
    // Moving a number to another field, or typing one, changes this list.
    await expect(fields.join('\n') + '\n').toMatchFileSnapshot('fields/explore.txt');
  });
});
