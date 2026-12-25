import type { CSSProperties } from 'react';
import { signed } from '../lib/format';
import { normalizeWhitespace, tokenizeWithSpans } from '../lib/textSpans';
import { DataText, Num } from './Num';

interface Segment {
  text: string;
  /** The word's index in words, or null for the text between words. */
  word: number | null;
}

/**
 * The headline as the explainer split it: its words, with the text between them. When the
 * site's tokenizer does not split the text into exactly these words, the words are shown
 * alone, joined by spaces, so every weight still sits on the word it belongs to.
 */
export function segments(text: string, words: string[]): Segment[] {
  const clean = normalizeWhitespace(text);
  const spans = tokenizeWithSpans(clean);
  const same = spans.length === words.length && spans.every((s, i) => s.token === words[i]);
  if (!same) {
    return words.flatMap((w, i) => [
      ...(i > 0 ? [{ text: ' ', word: null }] : []),
      { text: w, word: i },
    ]);
  }
  const out: Segment[] = [];
  let cursor = 0;
  spans.forEach((s, i) => {
    if (s.start > cursor) out.push({ text: clean.slice(cursor, s.start), word: null });
    out.push({ text: s.token, word: i });
    cursor = s.end;
  });
  return out;
}

/**
 * Each word shaded by its weight: a word that raised the probability of the explained label
 * in one colour, one that lowered it in another, the shade relative to the strongest word of
 * this explanation. The weight is also in the text, for readers who do not see the colours.
 */
export function WordWeights({
  text,
  words,
  weights,
  live = false,
}: {
  text: string;
  words: string[];
  weights: number[];
  /** Weights computed in the browser, not values of the site data. */
  live?: boolean;
}) {
  const max = weights.reduce((m, w) => Math.max(m, Math.abs(w)), 0);
  return (
    <p className="ww">
      {segments(text, words).map((seg, i) => {
        if (seg.word === null) return <span key={i}>{seg.text}</span>;
        const weight = weights[seg.word] ?? 0;
        const strength = max === 0 ? 0 : Math.abs(weight) / max;
        return (
          <span
            key={i}
            className="ww__word"
            data-sign={weight > 0 ? 'raise' : weight < 0 ? 'lower' : 'none'}
            style={{ '--strength': strength.toFixed(3) } as CSSProperties}
            title={signed(weight)}
          >
            {live ? seg.text : <DataText>{seg.text}</DataText>}
            <span className="visually-hidden">
              {' '}
              ({live ? signed(weight) : <Num value={weight} as={signed} />})
            </span>
          </span>
        );
      })}
    </p>
  );
}

/** The words with the largest weights, strongest first, as text. */
export function StrongestWords({
  words,
  weights,
  count = 3,
  live = false,
}: {
  words: string[];
  weights: number[];
  count?: number;
  live?: boolean;
}) {
  const order = words
    .map((w, i) => ({ w, weight: weights[i] ?? 0 }))
    .filter((x) => x.weight !== 0)
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, count);
  if (order.length === 0) return <p className="ww-top">No word changed the probability.</p>;
  return (
    <p className="ww-top">
      Strongest:{' '}
      {order.map((x, i) => (
        <span key={i}>
          {i > 0 ? ', ' : ''}
          <span className="ww-top__word">{live ? x.w : <DataText>{x.w}</DataText>}</span>{' '}
          {live ? signed(x.weight) : <Num value={x.weight} as={signed} />}
        </span>
      ))}
    </p>
  );
}

export function WeightLegend({ label }: { label: string }) {
  return (
    <p className="ww-legend">
      <span>
        <span className="ww-legend__swatch" data-sign="raise" aria-hidden="true" /> Raised the
        probability of {label}
      </span>
      <span>
        <span className="ww-legend__swatch" data-sign="lower" aria-hidden="true" /> Lowered it
      </span>
      <span>A stronger shade is a larger weight within this explanation.</span>
    </p>
  );
}
