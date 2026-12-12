import type { Rng } from './rng.js';

/** Laplace noise with the given scale (inverse CDF). */
export function laplace(scale: number, rng: Rng): number {
  const u = rng.next() - 0.5;
  return -scale * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
}

export function gaussian(sigma: number, rng: Rng): number {
  return sigma * rng.normal();
}

/**
 * Gaussian-mechanism sigma for (epsilon, delta)-DP with the given L2
 * sensitivity: sigma = sqrt(2 ln(1.25/delta)) * sensitivity / epsilon.
 */
export function gaussianSigma(epsilon: number, delta: number, sensitivity = 1): number {
  return (sensitivity * Math.sqrt(2 * Math.log(1.25 / delta))) / epsilon;
}
