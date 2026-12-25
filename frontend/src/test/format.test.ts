import { describe, expect, it } from 'vitest';
import {
  count,
  fixed,
  interval,
  megabytes,
  percent,
  plain,
  scientific,
  signed,
} from '../lib/format';

describe('fixed', () => {
  it('rounds as Python formats a float, to the nearest decimal', () => {
    expect(fixed(0.8968, 3)).toBe('0.897');
    expect(fixed(0.20049999999999998, 3)).toBe('0.200');
    expect(fixed(1.0, 3)).toBe('1.000');
    expect(fixed(85.463627, 1)).toBe('85.5');
  });

  it('breaks an exact tie to the even digit, as Python does and toFixed does not', () => {
    // 0.8125 and 0.0625 are exact in binary, so they lie exactly between two decimals.
    expect((0.8125).toFixed(3)).toBe('0.813');
    expect(fixed(0.8125, 3)).toBe('0.812');
    expect(fixed(0.0625, 3)).toBe('0.062');
    expect(fixed(0.1875, 3)).toBe('0.188');
    expect(fixed(-0.8125, 3)).toBe('-0.812');
    expect(fixed(2.5, 0)).toBe('2');
    expect(fixed(3.5, 0)).toBe('4');
  });

  it('does not take a value just off a tie for one', () => {
    // 0.0005 is not exact in binary: the double is a little above it.
    expect(fixed(0.0005, 3)).toBe('0.001');
    expect(fixed(0.0015, 3)).toBe('0.002');
  });

  it('refuses a number it cannot show', () => {
    expect(() => fixed(Number.NaN, 3)).toThrow(/not a finite number/);
  });
});

describe('the signs', () => {
  it('prints a value that rounds to zero as zero, never with a sign', () => {
    expect(plain(-0.0001)).toBe('0.000');
    expect(signed(-0.0001)).toBe('0.000');
    expect(signed(0)).toBe('0.000');
  });

  it('uses a typographic minus and a plus for differences', () => {
    expect(plain(-0.0214)).toBe('−0.021');
    expect(signed(0.2006)).toBe('+0.201');
    expect(signed(-0.0214)).toBe('−0.021');
  });

  it('writes an interval with the same rule as its value', () => {
    expect(interval(0.1625, 0.2359)).toBe('[0.163, 0.236]');
    expect(interval(-0.0978, 0.0491, 3, true)).toBe('[−0.098, +0.049]');
  });
});

describe('counts and sizes', () => {
  it('groups thousands as the report does', () => {
    expect(count(10000)).toBe('10,000');
    expect(count(342)).toBe('342');
  });

  it('gives a share as a percentage', () => {
    expect(percent(0.75)).toBe('75.0%');
    expect(percent(0.11403508771929825)).toBe('11.4%');
  });

  it('gives a file size in megabytes of a million bytes', () => {
    expect(megabytes(85463627)).toBe('85.5 MB');
  });

  it('gives a tiny gap in scientific notation', () => {
    expect(scientific(1.0772496186195468e-6)).toBe('1.1e−6');
    expect(scientific(0.0001)).toBe('1.0e−4');
  });
});
