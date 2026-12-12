import { describe, expect, it } from 'vitest';
import {
  Rng,
  cosine,
  cosineQuantized,
  gaussianSigma,
  ndcgAtK,
  normalize,
  quantize,
} from '../src/index.js';

describe('Rng', () => {
  it('is deterministic for the same seed', () => {
    const a = new Rng(42);
    const b = new Rng(42);
    for (let i = 0; i < 10; i++) expect(a.next()).toBe(b.next());
  });

  it('differs across seeds', () => {
    expect(new Rng(1).next()).not.toBe(new Rng(2).next());
  });

  it('dirichlet samples sum to 1', () => {
    const d = new Rng(3).dirichlet(new Array<number>(10).fill(0.5));
    expect(d.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 10);
  });
});

describe('vector', () => {
  it('quantized cosine approximates the float cosine', () => {
    const rng = new Rng(7);
    const a = normalize(Float64Array.from({ length: 128 }, () => rng.normal()));
    const b = normalize(Float64Array.from({ length: 128 }, () => rng.normal()));
    expect(cosineQuantized(quantize(a), quantize(b))).toBeCloseTo(cosine(a, b), 2);
  });
});

describe('dp', () => {
  it('gaussianSigma matches the analytic formula', () => {
    const eps = 1;
    const delta = 1e-5;
    expect(gaussianSigma(eps, delta)).toBeCloseTo(
      Math.sqrt(2 * Math.log(1.25 / delta)) / eps,
      12,
    );
  });
});

describe('stats', () => {
  it('ndcg is 1 for a perfect ranking', () => {
    expect(ndcgAtK([3, 2, 1], 3)).toBeCloseTo(1, 12);
  });

  it('ndcg penalizes a reversed ranking', () => {
    expect(ndcgAtK([1, 2, 3], 3)).toBeLessThan(1);
  });

  it('ndcg measures retrieval against the full ideal pool', () => {
    expect(ndcgAtK([1], 1, [3, 2, 1])).toBeLessThan(1);
  });

  it('ndcg clamps negative relevance in the gain', () => {
    expect(ndcgAtK([-1], 1, [1])).toBe(0);
  });
});
