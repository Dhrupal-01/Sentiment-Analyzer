import type { SiteData } from '../data/siteData';

/** The name the site gives a model key, "pooled" included. */
export function modelNamer(data: SiteData): (key: string) => string {
  const names = new Map(data.models.map((m) => [m.id, m.name]));
  const pooled = data.results.faithfulness.pooled_title;
  return (key) => (key === 'pooled' ? pooled : (names.get(key) ?? key));
}

/** A lookup that fails loudly: the site data is checked, so a missing key is a bug. */
export function byKey<T extends { key: string }>(items: T[]): (key: string) => T {
  const map = new Map(items.map((item) => [item.key, item]));
  return (key) => {
    const item = map.get(key);
    if (!item) throw new Error(`The site data has no entry "${key}"`);
    return item;
  };
}
