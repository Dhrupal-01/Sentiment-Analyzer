import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { SITE_DATA_URL } from '../data/useSiteData';
import { committedSiteData, tracePage } from './numbers';

const text = readFileSync(resolve(__dirname, '../../public/data/site-data.json'), 'utf-8');

function serving(body: string, status = 200) {
  return vi.fn(async () => new Response(body, { status }));
}

afterEach(() => {
  window.location.hash = '';
});

describe('the site', () => {
  it('reads only its own data file, and no API', async () => {
    // Every request the page makes goes through fetch, whoever makes it.
    const requests = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementation(async () => new Response(text, { status: 200 }));
    render(<App />);
    expect(await screen.findByRole('heading', { level: 1, name: 'Results' })).toBeTruthy();
    expect(requests.mock.calls.map((call) => String(call[0]))).toEqual([SITE_DATA_URL]);
    requests.mockRestore();
  });

  it('has three pages and no headlines feed or topics', async () => {
    render(<App fetcher={serving(text)} />);
    await screen.findByRole('heading', { level: 1, name: 'Results' });
    const nav = screen.getByRole('navigation', { name: 'Main' });
    expect(
      within(nav)
        .getAllByRole('link')
        .map((a) => a.textContent)
    ).toEqual(['Results', 'Explore', 'Try a headline']);
    expect(screen.queryByText(/add topic/i)).toBeNull();
    expect(screen.queryByText(/API/)).toBeNull();
  });

  it('opens the page the address names', async () => {
    window.location.hash = '#/explore';
    render(<App fetcher={serving(text)} />);
    expect(
      await screen.findByRole('heading', { level: 1, name: 'Explore the headlines' })
    ).toBeTruthy();
  });

  it('credits the datasets in the footer, from the data', async () => {
    const { container } = render(<App fetcher={serving(text)} />);
    await screen.findByRole('heading', { level: 1, name: 'Results' });
    const footer = container.querySelector('footer') as HTMLElement;
    for (const d of committedSiteData().datasets) {
      expect(footer).toHaveTextContent(`${d.name} (${d.licence})`);
    }
    expect(tracePage(container, committedSiteData())).toEqual([]);
  });

  it('says why when the data cannot be loaded', async () => {
    render(<App fetcher={serving('not found', 404)} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('HTTP 404');
  });

  it('lets the visitor try again when the data could not be loaded', async () => {
    const fetcher = vi
      .fn()
      .mockResolvedValueOnce(new Response('busy', { status: 503 }))
      .mockResolvedValue(new Response(text, { status: 200 }));
    render(<App fetcher={fetcher} />);
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('HTTP 503');
    await userEvent.click(within(alert).getByRole('button', { name: 'Try again' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Results' })).toBeTruthy();
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it('shows why a page failed, instead of a blank page', async () => {
    const broken = JSON.parse(text) as {
      results: { faithfulness: { comparisons: { kind: string; id: number | null }[] } };
    };
    const main = broken.results.faithfulness.comparisons.find((c) => c.kind === 'main');
    if (!main) throw new Error('no main comparison');
    main.id = null;
    vi.spyOn(console, 'error').mockImplementation(() => {});
    render(<App fetcher={serving(JSON.stringify(broken))} />);
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('A main comparison in the site data has no number.');
    expect(within(alert).getByRole('button', { name: 'Reload the page' })).toBeTruthy();
    // The other pages still open.
    window.location.hash = '#/try';
    expect(await screen.findByRole('heading', { level: 1, name: 'Try a headline' })).toBeTruthy();
  });

  it('refuses data that does not match its schema, and says where', async () => {
    const broken = JSON.parse(text) as { live_model: { bytes: unknown } };
    broken.live_model.bytes = '85 MB';
    render(<App fetcher={serving(JSON.stringify(broken))} />);
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('does not match its schema');
    expect(alert).toHaveTextContent('live_model.bytes');
  });
});
