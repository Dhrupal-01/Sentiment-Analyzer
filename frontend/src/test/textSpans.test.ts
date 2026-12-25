import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { normalizeWhitespace, rebuildText, tokenizeWithSpans } from '../lib/textSpans';

// tests/explain_cases.py
const DECIMAL =
  'Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period ' +
  'in 2007 representing 7.7 % of net sales .';
const HYPHEN =
  'Net income from life insurance rose to EUR 16.5 mn from EUR 14.0 mn , and net income ' +
  'from non-life insurance to EUR 22.6 mn from EUR 15.2 mn in 2009 .';
const COMPANYS = "At the end of March 2009 , the company's loans amounted to EUR 10.113 mn .";

describe('tokenizeWithSpans and rebuildText, as tests/test_text_rebuild.py pins them', () => {
  it('keeps the text exactly when every word is kept', () => {
    for (const text of [DECIMAL, HYPHEN, COMPANYS]) {
      const spans = tokenizeWithSpans(text);
      expect(rebuildText(text, spans, new Set(spans.map((_, i) => i)))).toBe(text);
    }
  });

  it('keeps the gap between words that touched, and joins others with one space', () => {
    const spans = tokenizeWithSpans(DECIMAL);
    const at = spans.findIndex((s) => s.token === '13');
    expect(rebuildText(DECIMAL, spans, new Set([at, at + 1, at + 2]))).toBe('13.1');
    expect(rebuildText(DECIMAL, spans, new Set([at - 1, at]))).toBe('EUR 13');
    expect(rebuildText(DECIMAL, spans, new Set([at, at + 2]))).toBe('13 1');
    expect(rebuildText(DECIMAL, spans, new Set([0, spans.length - 1]))).toBe('Operating .');
    expect(rebuildText(DECIMAL, spans, new Set())).toBe('');
  });

  it('keeps hyphenated words whole and splits off an apostrophe', () => {
    expect(tokenizeWithSpans(HYPHEN).map((s) => s.token)).toContain('non-life');
    expect(tokenizeWithSpans("the company's loans").map((s) => s.token)).toEqual([
      'the',
      'company',
      "'",
      's',
      'loans',
    ]);
  });

  it('treats letters of any script as word characters, as Python does', () => {
    expect(tokenizeWithSpans('Café Zürich ₹500').map((s) => s.token)).toEqual([
      'Café',
      'Zürich',
      '₹',
      '500',
    ]);
  });
});

describe('normalizeWhitespace', () => {
  it('splits on the whitespace Python splits on, not JavaScript’s', () => {
    expect(normalizeWhitespace('  Sensex\t rises\u00a0 200\u001cpoints \n')).toBe(
      'Sensex rises 200 points'
    );
    // U+FEFF is JavaScript whitespace but not Python's
    expect(normalizeWhitespace('a\ufeffb')).toBe('a\ufeffb');
  });
});

describe('the port against Python', () => {
  interface Saved {
    models: Record<string, { records: { text: string; words: string[] }[] }>;
  }
  const path = resolve(__dirname, '../../../reports/demo/explanations.json');
  const saved = JSON.parse(readFileSync(path, 'utf-8')) as Saved;
  const records = Object.values(saved.models).flatMap((m) => m.records);

  it('splits every explained headline into the words Python split it into', () => {
    expect(records.length).toBeGreaterThan(0);
    for (const record of records) {
      const words = tokenizeWithSpans(normalizeWhitespace(record.text)).map((s) => s.token);
      expect(words).toEqual(record.words);
    }
  });
});
