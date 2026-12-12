/**
 * Vector helpers. Embeddings are int8-quantized for storage and ranking
 * (Int8Array + per-vector scale), matching the client SDK design.
 */
export interface Quantized {
  data: Int8Array;
  scale: number;
  /** L2 norm of the quantized integer vector. */
  norm: number;
}

export function normalize(v: Float64Array): Float64Array {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

export function cosine(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const d = Math.sqrt(na * nb);
  return d === 0 ? 0 : dot / d;
}

export function quantize(v: Float64Array): Quantized {
  let maxAbs = 0;
  for (let i = 0; i < v.length; i++) {
    const a = Math.abs(v[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs / 127 || 1e-12;
  const data = new Int8Array(v.length);
  let sq = 0;
  for (let i = 0; i < v.length; i++) {
    const q = Math.max(-127, Math.min(127, Math.round(v[i] / scale)));
    data[i] = q;
    sq += q * q;
  }
  return { data, scale, norm: Math.sqrt(sq) };
}

export function dotInt8(a: Int8Array, b: Int8Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function cosineQuantized(a: Quantized, b: Quantized): number {
  const d = a.norm * b.norm;
  return d === 0 ? 0 : dotInt8(a.data, b.data) / d;
}
