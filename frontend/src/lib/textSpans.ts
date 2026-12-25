/**
 * The words of a headline, as the project's explainers split it: a port of
 * src/news_sentiment/explain/tokenizer.py. The live occlusion explanation deletes these words,
 * so they must be the words the evaluated explanations deleted.
 */

export interface TokenSpan {
  token: string;
  start: number;
  end: number;
}

// Python's str.isspace() characters, which str.split() and the regex's \s use. JavaScript's
// \s differs: it lacks U+001C to U+001F and U+0085, and adds U+FEFF.
const SPACE =
  '\\t\\n\\v\\f\\r \\u001c-\\u001f\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
// Python's \w: letters, digits and numerals of any script, and the underscore.
const WORD = '\\p{L}\\p{N}_';

const WORDS = new RegExp(`[${WORD}]+(?:-[${WORD}]+)+|[${WORD}]+|[^${WORD}${SPACE}]`, 'gu');
const RUNS_OF_SPACE = new RegExp(`[${SPACE}]+`, 'u');

/** Collapse every run of whitespace to one space and strip both ends: " ".join(text.split()). */
export function normalizeWhitespace(text: string): string {
  return text
    .split(RUNS_OF_SPACE)
    .filter((part) => part !== '')
    .join(' ');
}

/** Words, hyphenated words and single punctuation marks, with their offsets in text. */
export function tokenizeWithSpans(text: string): TokenSpan[] {
  const spans: TokenSpan[] = [];
  for (const match of text.matchAll(WORDS)) {
    const start = match.index;
    spans.push({ token: match[0], start, end: start + match[0].length });
  }
  return spans;
}

/**
 * The text with only the kept words: two kept words that touched keep the gap between them,
 * and words with others deleted between them are joined by one space.
 */
export function rebuildText(text: string, spans: TokenSpan[], keep: Set<number>): string {
  const kept = [...keep].filter((i) => i >= 0 && i < spans.length).sort((a, b) => a - b);
  const first = kept[0];
  if (first === undefined) return '';
  const span = (i: number): TokenSpan => spans[i] as TokenSpan;
  const parts = [text.slice(span(first).start, span(first).end)];
  for (let k = 1; k < kept.length; k += 1) {
    const prev = kept[k - 1] as number;
    const cur = kept[k] as number;
    parts.push(cur === prev + 1 ? text.slice(span(prev).end, span(cur).start) : ' ');
    parts.push(text.slice(span(cur).start, span(cur).end));
  }
  return parts.join('');
}
