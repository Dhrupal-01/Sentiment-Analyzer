/**
 * How the site writes the reports' numbers. The reports' Markdown tables are written by
 * Python, so a value here must read as Python formats it: format(x, ".3f") rounds the exact
 * binary value to the nearest decimal, and breaks an exact tie to the even digit, where
 * Number.prototype.toFixed rounds it away from zero.
 */

const MINUS = '−';

/** Python's format(x, f".{digits}f"). */
export function fixed(x: number, digits: number): string {
  if (!Number.isFinite(x)) throw new Error(`not a finite number: ${x}`);
  const text = x.toFixed(digits);
  // toFixed(100) writes the exact binary value; past that, no double this site shows is a tie.
  const exact = Math.abs(x).toFixed(100);
  const point = exact.indexOf('.');
  const kept = digits === 0 ? exact.slice(0, point) : exact.slice(0, point + 1 + digits);
  const rest = exact.slice(point + 1 + digits);
  if (!/^50*$/.test(rest)) return text;
  const last = Number(kept.charAt(kept.length - 1));
  if (last % 2 === 1) return text;
  return (x < 0 ? '-' : '') + kept;
}

function minus(text: string): string {
  return text.replace('-', MINUS);
}

function isZero(text: string): boolean {
  return /^[-+]?[0.]+$/.test(text);
}

/** A value, with a typographic minus; one that rounds to zero is zero, not −0.000. */
export function plain(x: number, digits = 3): string {
  const text = fixed(x, digits);
  return isZero(text) ? text.replace(/^[-+]/, '') : minus(text);
}

/** A difference: +0.201, −0.021, and 0.000 for one that rounds to zero. */
export function signed(x: number, digits = 3): string {
  const text = plain(x, digits);
  return isZero(text) || text.startsWith(MINUS) ? text : `+${text}`;
}

/** An interval, written with the same rule as its value. */
export function interval(low: number, high: number, digits = 3, sign = false): string {
  const f = sign ? signed : plain;
  return `[${f(low, digits)}, ${f(high, digits)}]`;
}

/** A share as a percentage: Python's format(x, ".1%"). */
export function percent(x: number, digits = 1): string {
  return `${fixed(x * 100, digits)}%`;
}

/** A whole number with its thousands grouped: Python's format(n, ","). */
export function count(n: number): string {
  if (!Number.isInteger(n)) throw new Error(`not a whole number: ${n}`);
  return n.toLocaleString('en-US');
}

/** A file size in megabytes of 10^6 bytes, to one decimal. */
export function megabytes(bytes: number): string {
  return `${fixed(bytes / 1e6, 1)} MB`;
}

/** A small number in scientific notation: 1.1e−6. */
export function scientific(x: number, digits = 1): string {
  return x.toExponential(digits).replaceAll('-', MINUS).replace('e+', 'e');
}
