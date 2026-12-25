import { describe, expect, it } from 'vitest';
import { buildHash, parseHash } from '../lib/router';

describe('hash routes', () => {
  it('round-trips a page and its parameters', () => {
    const hash = buildHash('explore', { set: 'sentfin_single_test', q: undefined });
    expect(hash).toBe('#/explore?set=sentfin_single_test');
    const route = parseHash(hash);
    expect(route.page).toBe('explore');
    expect(route.params.get('set')).toBe('sentfin_single_test');
  });

  it('opens the results for the bare address and for unknown paths', () => {
    expect(buildHash('results')).toBe('#/');
    expect(parseHash('').page).toBe('results');
    expect(parseHash('#/headlines').page).toBe('results');
    expect(parseHash('#/try').page).toBe('try');
  });
});
