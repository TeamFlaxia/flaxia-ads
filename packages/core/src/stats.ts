export function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

export function median(xs: number[]): number {
  return quantile(xs, 0.5);
}

export function quantile(xs: number[], q: number): number {
  if (xs.length === 0) return 0;
  const sorted = [...xs].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
  return sorted[idx];
}

/**
 * NDCG@k with exponential gain. `relevances` are in ranked order.
 * `idealPool` (when given) is the full candidate relevance list used for the
 * ideal DCG, so retrieval quality is measured and not just ordering within
 * the retrieved set. Relevances are expected to be non-negative.
 */
export function ndcgAtK(relevances: number[], k: number, idealPool?: number[]): number {
  const gain = (r: number) => Math.pow(2, Math.max(0, r)) - 1;
  let dcg = 0;
  for (let i = 0; i < Math.min(k, relevances.length); i++) {
    dcg += gain(relevances[i]) / Math.log2(i + 2);
  }
  const ideal = [...(idealPool ?? relevances)].sort((a, b) => b - a);
  let idcg = 0;
  for (let i = 0; i < Math.min(k, ideal.length); i++) {
    idcg += gain(ideal[i]) / Math.log2(i + 2);
  }
  return idcg === 0 ? 0 : dcg / idcg;
}
