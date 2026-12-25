import { useEffect, useState } from 'react';

export type Page = 'results' | 'explore' | 'try';

export interface Route {
  page: Page;
  params: URLSearchParams;
}

const PAGES: Record<string, Page> = {
  '': 'results',
  results: 'results',
  explore: 'explore',
  try: 'try',
};

export function parseHash(hash: string): Route {
  const raw = hash.replace(/^#\/?/, '');
  const [path = '', query = ''] = raw.split('?');
  const page = PAGES[path] ?? 'results';
  return { page, params: new URLSearchParams(query) };
}

export function buildHash(
  page: Page,
  params?: Record<string, string | number | undefined>
): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params ?? {})) {
    if (value !== undefined && value !== '') search.set(key, String(value));
  }
  const query = search.toString();
  const path = page === 'results' ? '' : page;
  return `#/${path}${query ? `?${query}` : ''}`;
}

/** Hash routing keeps the site working on GitHub Pages, which has no rewrite rules. */
export function useHashRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return route;
}
