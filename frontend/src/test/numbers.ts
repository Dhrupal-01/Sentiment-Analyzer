/**
 * The test that no number on the site is typed by hand.
 *
 * Every number a page shows comes through <Num>, which keeps the exact value it shows, or
 * inside <DataText>, text taken whole from the site data. tracePage then checks that:
 * - each <Num> holds a value of the site data, exactly, and shows it in one of the site's
 *   formats;
 * - each <DataText> is a string of the site data;
 * - no other number appears in the page's text.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseSiteData, type SiteData } from '../data/siteData';
import { count, fixed, megabytes, percent, plain, scientific, signed } from '../lib/format';

export function committedSiteData(): SiteData {
  const text = readFileSync(resolve(__dirname, '../../public/data/site-data.json'), 'utf-8');
  return parseSiteData(JSON.parse(text));
}

// A number not inside a word: "int8", "F1" and "SHA-256" hold none. Thousands are grouped by
// commas of three digits, so "42, 43" is two numbers.
const NUMBER = /(?<![\p{L}\p{N}_.\-−])[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[−-]?\d+)?%?/gu;
// Names, not values: a decision record, a table.
const NAMES = [/\bADR-\d+/g, /\b[Tt]able \d(?!\d)/g];

export function numbersIn(text: string): string[] {
  let rest = text;
  for (const name of NAMES) rest = rest.replace(name, ' ');
  return [...rest.matchAll(NUMBER)].map((m) => m[0]);
}

/** Every way the site writes a number. */
export function renderings(n: number): string[] {
  const out = [String(n)];
  for (let d = 0; d <= 4; d += 1) out.push(fixed(n, d), plain(n, d), signed(n, d));
  out.push(percent(n, 0), percent(n, 1), scientific(n, 1));
  if (Number.isInteger(n)) out.push(count(n), megabytes(n));
  return out;
}

function contents(data: unknown): { values: Set<number>; strings: Set<string> } {
  const values = new Set<number>();
  const strings = new Set<string>();
  const walk = (value: unknown): void => {
    if (typeof value === 'number') values.add(value);
    else if (typeof value === 'string') strings.add(value);
    else if (Array.isArray(value)) value.forEach(walk);
    else if (value && typeof value === 'object') Object.values(value).forEach(walk);
  };
  walk(data);
  return { values, strings };
}

/** What is wrong with the numbers of a page: an empty list when every one traces to data. */
export function tracePage(root: Element, data: unknown): string[] {
  const { values, strings } = contents(data);
  const problems: string[] = [];
  root.querySelectorAll('[data-n]').forEach((e) => {
    const value = Number(e.getAttribute('data-n'));
    const shown = e.textContent ?? '';
    if (!values.has(value)) problems.push(`${shown}: ${value} is not a value of the site data`);
    if (!renderings(value).includes(shown)) problems.push(`${shown} does not show ${value}`);
  });
  root.querySelectorAll('[data-text]').forEach((e) => {
    if (!strings.has(e.textContent ?? '')) problems.push(`"${e.textContent}" is not site data`);
  });
  const copy = root.cloneNode(true) as Element;
  copy.querySelectorAll('[data-n], [data-text], [data-untraced]').forEach((e) => {
    e.replaceWith(' ');
  });
  // Separate cells, items and paragraphs, as a reader sees them.
  copy
    .querySelectorAll('td, th, li, p, option, summary, h2, h3, caption')
    .forEach((e) => e.append(' '));
  for (const n of numbersIn(copy.textContent ?? '')) problems.push(`${n} is typed, not data`);
  return problems;
}
