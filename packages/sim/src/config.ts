/**
 * M0 simulation configuration. All numbers are explicit so experiments are
 * reproducible and comparable across runs.
 */
export interface SimConfig {
  seed: number;
  topics: number;
  dim: number;
  users: number;
  advertisers: number;
  ads: number;
  pages: number;
  days: number;
  /** Mean sessions per user per day (Poisson). */
  sessionsPerUserPerDay: number;
  slotsPerSession: number;
  catalogSize: number;
  topK: number;
  /** Probability of uniform exploration inside the top-K. */
  exploration: number;
  /** Inverse softmax temperature (sharpness) applied to ranking scores. */
  softmaxBeta: number;
  epsilon: number;
  delta: number;
  kThreshold: number;
  botFraction: number;
  /** Daily cap of reports a bot identity can emit (anonymous token budget). */
  botReportsPerDay: number;
  dailyCap: number;
  positionDecay: number;
  /** Dirichlet concentration for topic mixtures. */
  alpha: number;
  /** Noise added to topic mixtures when synthesizing embeddings. */
  embeddingNoise: number;
  clickBias: number;
  clickRelevance: number;
  clickPosition: number;
  clickQuality: number;
  interestEma: number;
  clickBoost: number;
}

export const defaultConfig: SimConfig = {
  seed: 42,
  topics: 32,
  dim: 256,
  users: 2400,
  advertisers: 80,
  ads: 600,
  pages: 1000,
  days: 24,
  sessionsPerUserPerDay: 2,
  slotsPerSession: 5,
  catalogSize: 100,
  topK: 5,
  exploration: 0.1,
  softmaxBeta: 10,
  epsilon: 1,
  delta: 1e-5,
  kThreshold: 50,
  botFraction: 0.05,
  botReportsPerDay: 2,
  dailyCap: 100,
  positionDecay: 0.08,
  alpha: 0.5,
  embeddingNoise: 0.35,
  clickBias: -6,
  clickRelevance: 6,
  clickPosition: -0.2,
  clickQuality: 1,
  interestEma: 0.05,
  clickBoost: 0.2,
};
