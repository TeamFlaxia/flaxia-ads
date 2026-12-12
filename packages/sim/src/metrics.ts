import { median, quantile } from '@flaxia/core';
import type { SimConfig } from './config.js';
import type { AdMeasurement } from './measurement.js';
import type { Event } from './simulation.js';
import type { World } from './generator.js';
import { cosineQuantized, Rng } from '@flaxia/core';

export interface ErrorSummary {
  median: number;
  p95: number;
  n: number;
}

export function ctr(events: Event[], humansOnly: boolean): number {
  let impressions = 0;
  let clicks = 0;
  for (const e of events) {
    if (!e.viewable) continue;
    if (humansOnly && e.isBot) continue;
    impressions++;
    if (e.clicked) clicks++;
  }
  return impressions === 0 ? 0 : clicks / impressions;
}

export function meanNdcg(values: number[]): number {
  if (values.length === 0) return 0;
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

/** Relative error of the DP estimate against the billing truth. */
export function billingError(measurements: AdMeasurement[]): ErrorSummary {
  const errs: number[] = [];
  for (const m of measurements) {
    if (m.estimate === null || m.trueCount === 0) continue;
    errs.push(Math.abs(m.estimate - m.trueCount) / m.trueCount);
  }
  return { median: median(errs), p95: quantile(errs, 0.95), n: errs.length };
}

/**
 * Relative error of the exact aggregate (pre-noise) against the billing
 * truth. Isolates structural bias (contribution bounding, bots) from DP noise.
 */
export function recoveredError(measurements: AdMeasurement[]): ErrorSummary {
  const errs: number[] = [];
  for (const m of measurements) {
    if (m.recovered === 0 || m.trueCount === 0) continue;
    errs.push(Math.abs(m.recovered - m.trueCount) / m.trueCount);
  }
  return { median: median(errs), p95: quantile(errs, 0.95), n: errs.length };
}

/** Relative error of the naive top-5/5 estimator against actual displays. */
export function oneOverFiveError(
  measurements: AdMeasurement[],
  displayedCounts: Int32Array,
): ErrorSummary {
  const errs: number[] = [];
  for (const m of measurements) {
    const actual = displayedCounts[m.adId];
    if (actual === 0) continue;
    errs.push(Math.abs(m.oneOverFive - actual) / actual);
  }
  return { median: median(errs), p95: quantile(errs, 0.95), n: errs.length };
}

export function suppressedFraction(measurements: AdMeasurement[]): number {
  let suppressed = 0;
  let relevant = 0;
  for (const m of measurements) {
    if (m.trueCount === 0) continue;
    relevant++;
    if (m.estimate === null) suppressed++;
  }
  return relevant === 0 ? 0 : suppressed / relevant;
}

/**
 * Bytes of one catalog response: int8 vectors plus minimal metadata
 * (ad id, category, bid, quant scale, quant norm).
 */
export function catalogPayloadBytes(cfg: SimConfig, metadataBytesPerAd = 22): number {
  return cfg.catalogSize * (cfg.dim + metadataBytesPerAd);
}

/** Median / p95 latency of ranking a 100-ad catalog with int8 dot products. */
export function benchmarkRanking(
  cfg: SimConfig,
  world: World,
  iterations = 5000,
): { medianMs: number; p95Ms: number } {
  const rng = new Rng(7);
  const ads = world.ads.slice(0, Math.min(cfg.catalogSize, world.ads.length)).map((a) => a.quantized);
  const userQ = world.users[0].interestQ;
  const times: number[] = [];

  // Warm-up.
  for (let i = 0; i < 200; i++) {
    let best = -Infinity;
    for (const ad of ads) best = Math.max(best, cosineQuantized(userQ, ad));
  }

  for (let it = 0; it < iterations; it++) {
    const t0 = performance.now();
    let best = -Infinity;
    let bestIdx = 0;
    for (let i = 0; i < ads.length; i++) {
      const s = cosineQuantized(userQ, ads[i]);
      if (s > best) {
        best = s;
        bestIdx = i;
      }
    }
    const dt = performance.now() - t0;
    times.push(dt);
    void bestIdx;
    void rng;
  }
  return { medianMs: median(times), p95Ms: quantile(times, 0.95) };
}
