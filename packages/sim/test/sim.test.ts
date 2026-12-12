import { describe, expect, it } from 'vitest';
import { Rng } from '@flaxia/core';
import { defaultConfig } from '../src/config.js';
import { generateWorld } from '../src/generator.js';
import { runSimulation } from '../src/simulation.js';
import { measure } from '../src/measurement.js';
import { billingError, catalogPayloadBytes, ctr } from '../src/metrics.js';

const small = {
  ...defaultConfig,
  users: 120,
  ads: 120,
  pages: 200,
  days: 3,
  slotsPerSession: 4,
};

const run = (policy: 'interest' | 'random' | 'context') => {
  const world = generateWorld(small, new Rng(1));
  return runSimulation(small, world, policy, new Rng(2));
};

describe('simulation', () => {
  it('is deterministic for a fixed seed', () => {
    expect(ctr(run('interest').events, true)).toBe(ctr(run('interest').events, true));
  });

  it('interest ranking beats random ranking on CTR', () => {
    expect(ctr(run('interest').events, true)).toBeGreaterThan(ctr(run('random').events, true));
  });

  it('catalog payload stays under 32 KiB', () => {
    expect(catalogPayloadBytes(defaultConfig)).toBeLessThanOrEqual(32 * 1024);
  });
});

describe('measurement', () => {
  it('prio shares reconstruct the bounded contribution count exactly', () => {
    const res = run('interest');
    const m = measure(
      small,
      res.events,
      res.top5Counts,
      { epsilon: 1, delta: 1e-5, kThreshold: 1, botReportCapPerDay: Infinity, contributionBound: 1 },
      new Rng(3),
    );
    const keys = new Set<string>();
    for (const e of res.events) if (e.viewable) keys.add(`${e.day}:${e.userId}:${e.adId}`);
    expect(m.reduce((s, x) => s + x.recovered, 0)).toBe(keys.size);
  });

  it('suppresses everything below the k threshold', () => {
    const res = run('interest');
    const m = measure(
      small,
      res.events,
      res.top5Counts,
      { epsilon: 1, delta: 1e-5, kThreshold: 1e9, botReportCapPerDay: Infinity, contributionBound: 1 },
      new Rng(3),
    );
    expect(m.every((x) => x.estimate === null)).toBe(true);
  });

  it('billing error shrinks as epsilon grows', () => {
    const res = run('interest');
    const opts = (epsilon: number) => ({
      epsilon,
      delta: 1e-5,
      kThreshold: 1, contributionBound: 1,
      botReportCapPerDay: Infinity,
    });
    const low = billingError(
      measure(small, res.events, res.top5Counts, opts(0.1), new Rng(3)),
    ).median;
    const high = billingError(
      measure(small, res.events, res.top5Counts, opts(100), new Rng(3)),
    ).median;
    expect(high).toBeLessThan(low);
  });
});
