import { Rng, gaussian, gaussianSigma } from '@flaxia/core';
import type { SimConfig } from './config.js';
import type { Event } from './simulation.js';

/**
 * Simulation of the privacy-preserving measurement pipeline:
 *
 *   1. contribution bounding (per user / ad / day)
 *   2. additive secret sharing between two aggregators
 *   3. exact aggregation (Prio-style: each aggregator only sees sums)
 *   4. k-threshold suppression
 *   5. Gaussian DP noise on the aggregate
 *
 * Assumption: the per-user daily contribution is bounded to L2 norm 1
 * (production would enforce this by clipping/subsampling), so the
 * Gaussian-mechanism sensitivity is 1.
 */
const P = 2147483647; // 2^31 - 1

export interface AdMeasurement {
  adId: number;
  /** Viewable human impressions (billing truth). */
  trueCount: number;
  /** Exact aggregate recovered from the two shares (pre-noise). */
  recovered: number;
  /** DP-noised estimate, or null when suppressed by the k-threshold. */
  estimate: number | null;
  top5Count: number;
  oneOverFive: number;
}

export interface MeasurementOptions {
  epsilon: number;
  delta: number;
  kThreshold: number;
  /** Daily report cap per bot identity (Infinity = uncapped). */
  botReportCapPerDay: number;
  /**
   * Per-user/ad/day contribution bound C. The Gaussian-mechanism sensitivity
   * is C, valid while the per-user daily report budget R <= C^2.
   */
  contributionBound: number;
  /** When false, bot reports are excluded entirely (ablation). Defaults to true. */
  includeBots?: boolean;
}

export function measure(
  cfg: SimConfig,
  events: Event[],
  top5Counts: Int32Array,
  opts: MeasurementOptions,
  rng: Rng,
): AdMeasurement[] {
  const A = cfg.ads;
  const trueCount = new Int32Array(A);
  const contributions = new Map<string, number>();
  const botReports = new Map<string, number>();

  for (const e of events) {
    if (!e.viewable) continue;
    if (!e.isBot) trueCount[e.adId]++;

    if (e.isBot) {
      if (opts.includeBots === false) continue;
      const key = `${e.day}:${e.userId}`;
      const used = botReports.get(key) ?? 0;
      if (used >= opts.botReportCapPerDay) continue;
      botReports.set(key, used + 1);
    }

    // Contribution bounding: at most `contributionBound` per user/ad/day.
    const key = `${e.day}:${e.userId}:${e.adId}`;
    contributions.set(key, (contributions.get(key) ?? 0) + 1);
  }

  // Additive secret shares held by two non-colluding aggregators.
  const share1 = new Float64Array(A);
  const share2 = new Float64Array(A);
  for (const [key, count] of contributions) {
    const adId = Number(key.split(':')[2]);
    const v = Math.min(count, opts.contributionBound);
    const s1 = rng.int(1, P - 1);
    const s2 = (v - s1 + P) % P;
    share1[adId] += s1;
    share2[adId] += s2;
  }

  const sigma = gaussianSigma(opts.epsilon, opts.delta, opts.contributionBound);
  const out: AdMeasurement[] = [];
  for (let a = 0; a < A; a++) {
    const recovered = (share1[a] + share2[a]) % P;
    const estimate =
      recovered >= opts.kThreshold
        ? Math.max(0, Math.round(recovered + gaussian(sigma, rng)))
        : null;
    out.push({
      adId: a,
      trueCount: trueCount[a],
      recovered,
      estimate,
      top5Count: top5Counts[a],
      oneOverFive: top5Counts[a] / 5,
    });
  }
  return out;
}
