import { Rng, normalize, quantize, type Quantized } from '@flaxia/core';
import type { SimConfig } from './config.js';

export interface User {
  id: number;
  topicDist: number[];
  interest: Float64Array;
  interestQ: Quantized;
  activity: number;
  isBot: boolean;
}

export interface Page {
  id: number;
  topicDist: number[];
  embedding: Float64Array;
  category: number;
}

export interface Ad {
  id: number;
  advertiserId: number;
  topicDist: number[];
  embedding: Float64Array;
  quantized: Quantized;
  bidCpm: number;
  budget: number;
  quality: number;
  category: number;
}

export interface World {
  topics: Float64Array[];
  users: User[];
  pages: Page[];
  ads: Ad[];
}

/** Topic mixture -> normalized embedding in the shared multimodal space. */
export function mixTopics(
  topics: Float64Array[],
  dist: number[],
  noise: number,
  rng: Rng,
): Float64Array {
  const d = topics[0].length;
  const out = new Float64Array(d);
  for (let t = 0; t < topics.length; t++) {
    const w = dist[t];
    if (w === 0) continue;
    const v = topics[t];
    for (let i = 0; i < d; i++) out[i] += w * v[i];
  }
  for (let i = 0; i < d; i++) out[i] += noise * rng.normal();
  return normalize(out);
}

export function generateWorld(cfg: SimConfig, rng: Rng): World {
  const topics: Float64Array[] = [];
  for (let t = 0; t < cfg.topics; t++) {
    const v = new Float64Array(cfg.dim);
    for (let i = 0; i < cfg.dim; i++) v[i] = rng.normal();
    topics.push(normalize(v));
  }

  const alpha = new Array<number>(cfg.topics).fill(cfg.alpha);

  const users: User[] = [];
  for (let u = 0; u < cfg.users; u++) {
    const dist = rng.dirichlet(alpha);
    const interest = mixTopics(topics, dist, cfg.embeddingNoise, rng);
    users.push({
      id: u,
      topicDist: dist,
      interest,
      interestQ: quantize(interest),
      activity: cfg.sessionsPerUserPerDay * (0.5 + rng.next()),
      isBot: rng.next() < cfg.botFraction,
    });
  }

  const pages: Page[] = [];
  for (let p = 0; p < cfg.pages; p++) {
    const dist = rng.dirichlet(alpha);
    pages.push({
      id: p,
      topicDist: dist,
      embedding: mixTopics(topics, dist, cfg.embeddingNoise, rng),
      category: rng.categorical(dist),
    });
  }

  const ads: Ad[] = [];
  for (let a = 0; a < cfg.ads; a++) {
    const dist = rng.dirichlet(alpha);
    const embedding = mixTopics(topics, dist, cfg.embeddingNoise, rng);
    ads.push({
      id: a,
      advertiserId: rng.int(0, cfg.advertisers - 1),
      topicDist: dist,
      embedding,
      quantized: quantize(embedding),
      bidCpm: Math.round(rng.lognormal(Math.log(2.5), 0.6) * 100) / 100,
      budget: 100_000,
      quality: rng.next(),
      category: rng.categorical(dist),
    });
  }

  return { topics, users, pages, ads };
}
