import { cosineQuantized, type Quantized } from '@flaxia/core';
import type { Rng } from '@flaxia/core';
import type { Ad, User } from './generator.js';

export type PolicyName = 'random' | 'context' | 'interest' | 'hybrid';

export function scoreAds(
  policy: PolicyName,
  user: User,
  pageQ: Quantized,
  ads: Ad[],
  rng: Rng,
): number[] {
  const scores = new Array<number>(ads.length);
  switch (policy) {
    case 'random':
      for (let i = 0; i < ads.length; i++) scores[i] = rng.next();
      break;
    case 'context':
      for (let i = 0; i < ads.length; i++) scores[i] = cosineQuantized(pageQ, ads[i].quantized);
      break;
    case 'interest':
      for (let i = 0; i < ads.length; i++) scores[i] = cosineQuantized(user.interestQ, ads[i].quantized);
      break;
    case 'hybrid':
      for (let i = 0; i < ads.length; i++) {
        scores[i] =
          0.7 * cosineQuantized(user.interestQ, ads[i].quantized) +
          0.3 * cosineQuantized(pageQ, ads[i].quantized);
      }
      break;
  }
  return scores;
}
