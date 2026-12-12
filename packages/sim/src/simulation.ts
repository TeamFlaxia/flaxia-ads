import { Rng, cosine, ndcgAtK, quantize, cosineQuantized } from '@flaxia/core';
import type { SimConfig } from './config.js';
import type { World } from './generator.js';
import { scoreAds, type PolicyName } from './policies.js';

export interface Event {
  day: number;
  userId: number;
  adId: number;
  isBot: boolean;
  viewable: boolean;
  clicked: boolean;
  dwellMs: number;
  position: number;
}

export interface SimulationResult {
  events: Event[];
  top5Counts: Int32Array;
  displayedCounts: Int32Array;
  ndcg: number[];
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function normalizeInPlace(v: Float64Array): void {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
}

export function runSimulation(
  cfg: SimConfig,
  world: World,
  policy: PolicyName,
  rng: Rng,
): SimulationResult {
  const events: Event[] = [];
  const top5Counts = new Int32Array(world.ads.length);
  const displayedCounts = new Int32Array(world.ads.length);
  const ndcg: number[] = [];

  const A = world.ads.length;
  const budget = world.ads.map((a) => a.budget);
  const dailySpent = new Int32Array(A);

  for (let day = 0; day < cfg.days; day++) {
    dailySpent.fill(0);
    for (const user of world.users) {
      const sessions = user.isBot ? 1 : rng.poisson(user.activity);
      for (let s = 0; s < sessions; s++) {
        for (let slot = 0; slot < cfg.slotsPerSession; slot++) {
          const page = world.pages[rng.int(0, world.pages.length - 1)];
          const pageQ = quantize(page.embedding);

          const eligible: number[] = [];
          for (let a = 0; a < A; a++) {
            if (budget[a] > 0 && dailySpent[a] < cfg.dailyCap) eligible.push(a);
          }
          if (eligible.length === 0) continue;
          rng.shuffle(eligible);
          const catalog = eligible.slice(0, Math.min(cfg.catalogSize, eligible.length));
          const catalogAds = catalog.map((i) => world.ads[i]);
          const scores = scoreAds(policy, user, pageQ, catalogAds, rng);

          const order = catalog.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
          const top = order.slice(0, Math.min(cfg.topK, order.length));
          for (const idx of top) top5Counts[catalog[idx]]++;

          let pick: number;
          if (rng.next() < cfg.exploration || top.length === 1) {
            pick = top[rng.int(0, top.length - 1)];
          } else {
            let maxScore = -Infinity;
            for (const idx of top) if (scores[idx] > maxScore) maxScore = scores[idx];
            const weights: number[] = [];
            let sum = 0;
            for (const idx of top) {
              const e = Math.exp((scores[idx] - maxScore) * cfg.softmaxBeta);
              weights.push(e);
              sum += e;
            }
            let r = rng.next() * sum;
            pick = top[top.length - 1];
            for (let i = 0; i < top.length; i++) {
              r -= weights[i];
              if (r <= 0) {
                pick = top[i];
                break;
              }
            }
          }

          const ad = world.ads[catalog[pick]];
          displayedCounts[ad.id]++;
          budget[ad.id]--;
          dailySpent[ad.id]++;

          const tabActive = rng.next() < 0.9;
          const visProb = Math.max(0.2, 0.95 - cfg.positionDecay * slot);
          const viewable = tabActive && rng.next() < visProb;

          const rel = cosine(user.interest, ad.embedding);
          const dwellMs = viewable
            ? Math.round(rng.lognormal(Math.log(6000), 0.8) * (1 + Math.max(0, rel)))
            : 0;
          const clickP = user.isBot
            ? 0.02
            : sigmoid(
                cfg.clickBias +
                  cfg.clickRelevance * rel +
                  cfg.clickPosition * slot +
                  cfg.clickQuality * ad.quality,
              );
          const clicked = viewable && rng.next() < clickP;

          events.push({
            day,
            userId: user.id,
            adId: ad.id,
            isBot: user.isBot,
            viewable,
            clicked,
            dwellMs,
            position: slot,
          });

          const relOf = (ad: (typeof catalogAds)[number]) =>
            (cosineQuantized(user.interestQ, ad.quantized) + 1) / 2;
          const rels = top.map((idx) => relOf(catalogAds[idx]));
          const idealPool = catalogAds.map(relOf);
          ndcg.push(ndcgAtK(rels, cfg.topK, idealPool));

          if (!user.isBot && viewable) {
            const w = cfg.interestEma * Math.min(1, dwellMs / 5000);
            for (let i = 0; i < user.interest.length; i++) {
              user.interest[i] = (1 - w) * user.interest[i] + w * page.embedding[i];
            }
            if (clicked) {
              for (let i = 0; i < user.interest.length; i++) {
                user.interest[i] =
                  (1 - cfg.clickBoost) * user.interest[i] + cfg.clickBoost * ad.embedding[i];
              }
            }
            normalizeInPlace(user.interest);
            user.interestQ = quantize(user.interest);
          }
        }
      }
    }
  }

  return { events, top5Counts, displayedCounts, ndcg };
}
