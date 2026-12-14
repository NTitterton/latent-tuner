/**
 * Pure 256-D unit-hypersphere latent-space operations.
 * Zero DOM / React dependencies so all math is fast-testable in Vitest.
 */

import type { RankedSong, Song } from '../types';

export function normalize(v: ArrayLike<number>): Float32Array {
  const out = new Float32Array(v.length);
  let sumSq = 0;
  for (let i = 0; i < v.length; i++) {
    sumSq += v[i] * v[i];
  }
  const inv = sumSq > 1e-16 ? 1 / Math.sqrt(sumSq) : 0;
  for (let i = 0; i < v.length; i++) {
    out[i] = v[i] * inv;
  }
  return out;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    s += a[i] * b[i];
  }
  return s;
}

export function cosineAngleDeg(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const c = Math.max(-1, Math.min(1, dot(a, b)));
  return (Math.acos(c) * 180) / Math.PI;
}

/** Box-Muller standard normal using provided uniform RNG (defaults to Math.random). */
function randn(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function randomUnitVector(dim: number, rng: () => number = Math.random): Float32Array {
  const v = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    v[i] = randn(rng);
  }
  return normalize(v);
}

/** Add isotropic Gaussian perturbation of magnitude epsilon and re-project to S^(d-1). */
export function perturb(
  u: ArrayLike<number>,
  epsilon: number,
  rng: () => number = Math.random,
): Float32Array {
  const dim = u.length;
  const z = randomUnitVector(dim, rng);
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    out[i] = u[i] + epsilon * z[i];
  }
  return normalize(out);
}

/**
 * Exact geodesic step orthogonal to u by angleRad radians.
 * Useful for escaping local echo chambers while controlling exact angular distance.
 */
export function orthogonalPerturb(
  u: ArrayLike<number>,
  angleRad: number,
  rng: () => number = Math.random,
): Float32Array {
  const dim = u.length;
  const uNorm = normalize(u);
  const z = randomUnitVector(dim, rng);
  const proj = dot(z, uNorm);
  const perp = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    perp[i] = z[i] - proj * uNorm[i];
  }
  const perpUnit = normalize(perp);
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    out[i] = c * uNorm[i] + s * perpUnit[i];
  }
  return normalize(out);
}

/** Steer user vector along a unit axis vector by signed delta. */
export function steerAlongAxis(
  u: ArrayLike<number>,
  axis: ArrayLike<number>,
  delta: number,
): Float32Array {
  const dim = u.length;
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    out[i] = u[i] + delta * axis[i];
  }
  return normalize(out);
}

/** Spherical linear interpolation (great-circle geodesic) between unit vectors u0 and u1. */
export function slerp(
  u0: ArrayLike<number>,
  u1: ArrayLike<number>,
  t: number,
): Float32Array {
  const a = normalize(u0);
  const b = normalize(u1);
  const clampedT = Math.max(0, Math.min(1, t));
  const cosOmega = Math.max(-1, Math.min(1, dot(a, b)));
  const omega = Math.acos(cosOmega);

  const dim = a.length;
  const out = new Float32Array(dim);

  // Nearly identical -> linear fallback
  if (omega < 1e-4) {
    for (let i = 0; i < dim; i++) {
      out[i] = (1 - clampedT) * a[i] + clampedT * b[i];
    }
    return normalize(out);
  }

  // Nearly antipodal -> pick deterministic orthogonal midpoint direction
  if (Math.PI - omega < 1e-4) {
    const ortho = new Float32Array(dim);
    let minIdx = 0;
    for (let i = 1; i < dim; i++) {
      if (Math.abs(a[i]) < Math.abs(a[minIdx])) minIdx = i;
    }
    ortho[minIdx] = 1;
    const p = dot(ortho, a);
    for (let i = 0; i < dim; i++) ortho[i] -= p * a[i];
    const mid = normalize(ortho);
    const theta = Math.PI * clampedT;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    for (let i = 0; i < dim; i++) {
      out[i] = c * a[i] + s * mid[i];
    }
    return normalize(out);
  }

  const sinOmega = Math.sin(omega);
  const w0 = Math.sin((1 - clampedT) * omega) / sinOmega;
  const w1 = Math.sin(clampedT * omega) / sinOmega;
  for (let i = 0; i < dim; i++) {
    out[i] = w0 * a[i] + w1 * b[i];
  }
  return normalize(out);
}

/** Song alchemy: u' = norm(u + alpha * (plusVec - minusVec)). */
export function vectorArithmetic(
  u: ArrayLike<number>,
  plusVec: ArrayLike<number>,
  minusVec: ArrayLike<number>,
  alpha: number,
): Float32Array {
  const dim = u.length;
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    out[i] = u[i] + alpha * (plusVec[i] - minusVec[i]);
  }
  return normalize(out);
}

/** Exact opposite point on the hypersphere: -u. */
export function antipode(u: ArrayLike<number>): Float32Array {
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    out[i] = -u[i];
  }
  return normalize(out);
}

/** Repel user vector away from target vector by strength. */
export function repel(
  u: ArrayLike<number>,
  target: ArrayLike<number>,
  strength: number,
): Float32Array {
  const dim = u.length;
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    out[i] = u[i] - strength * target[i];
  }
  return normalize(out);
}

/** Compute normalized centroid of one or more vectors. */
export function centroid(vectors: ArrayLike<number>[]): Float32Array {
  if (vectors.length === 0) return new Float32Array(0);
  const dim = vectors[0].length;
  const sum = new Float32Array(dim);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) {
      sum[i] += v[i];
    }
  }
  return normalize(sum);
}

/** Unpack binary Int8 embeddings (little-endian: uint32 N, uint32 D, float32[N], int8[N*D]). */
export function unpackEmbeddingsInt8(buffer: ArrayBuffer): {
  numSongs: number;
  dim: number;
  embeddings: Float32Array;
} {
  const view = new DataView(buffer);
  const numSongs = view.getUint32(0, true);
  const dim = view.getUint32(4, true);
  const scalesOffset = 8;
  const dataOffset = scalesOffset + numSongs * 4;

  const scales = new Float32Array(buffer, scalesOffset, numSongs);
  const q = new Int8Array(buffer, dataOffset, numSongs * dim);
  const embeddings = new Float32Array(numSongs * dim);

  for (let i = 0; i < numSongs; i++) {
    const scale = scales[i] / 127;
    const base = i * dim;
    let sumSq = 0;
    for (let j = 0; j < dim; j++) {
      const val = q[base + j] * scale;
      embeddings[base + j] = val;
      sumSq += val * val;
    }
    const inv = sumSq > 1e-16 ? 1 / Math.sqrt(sumSq) : 0;
    for (let j = 0; j < dim; j++) {
      embeddings[base + j] *= inv;
    }
  }
  return { numSongs, dim, embeddings };
}

export function getSongVector(
  embeddings: Float32Array,
  songIndex: number,
  dim: number,
): Float32Array {
  const start = songIndex * dim;
  return embeddings.subarray(start, start + dim);
}

export interface RankOptions {
  topK?: number;
  discoverOnly?: boolean;
  newArtistsOnly?: boolean;
  knownArtists?: Set<string>;
  likedVideoIds?: Set<string>;
  dislikedVideoIds?: Set<string>;
  maxPerArtist?: number;
}

/** Fast cosine-similarity ranking across all songs in the catalog. */
export function rankCatalog(
  activeVec: ArrayLike<number>,
  homeVec: ArrayLike<number>,
  embeddings: Float32Array,
  songs: Song[],
  dim: number,
  options: RankOptions = {},
): RankedSong[] {
  const topK = options.topK ?? 60;
  const discoverOnly = options.discoverOnly ?? false;
  const newArtistsOnly = options.newArtistsOnly ?? false;
  const knownArtists = options.knownArtists;
  const liked = options.likedVideoIds;
  const disliked = options.dislikedVideoIds;
  const maxPerArtist = options.maxPerArtist ?? 3;

  const n = songs.length;
  const scored: { idx: number; score: number }[] = [];

  for (let i = 0; i < n; i++) {
    const s = songs[i];
    if (disliked?.has(s.videoId)) continue;
    if ((discoverOnly || newArtistsOnly) && (s.inLibrary || s.isLiked || liked?.has(s.videoId))) {
      continue;
    }
    if (newArtistsOnly && knownArtists) {
      const parts = s.artist.split(',').map((a) => a.trim().toLowerCase());
      if (parts.some((p) => knownArtists.has(p))) continue;
    }

    const base = i * dim;
    let dotProd = 0;
    for (let j = 0; j < dim; j++) {
      dotProd += activeVec[j] * embeddings[base + j];
    }
    scored.push({ idx: i, score: dotProd });
  }

  scored.sort((a, b) => b.score - a.score);
  const picked: { idx: number; score: number }[] = [];
  const artistCounts = new Map<string, number>();
  for (const entry of scored) {
    if (picked.length >= topK) break;
    const artistKey = songs[entry.idx].artist.toLowerCase();
    const c = artistCounts.get(artistKey) ?? 0;
    if (maxPerArtist > 0 && c >= maxPerArtist) continue;
    artistCounts.set(artistKey, c + 1);
    picked.push(entry);
  }

  return picked.map(({ idx, score }) => {
    const base = idx * dim;
    let homeScore = 0;
    for (let j = 0; j < dim; j++) {
      homeScore += homeVec[j] * embeddings[base + j];
    }
    return { song: songs[idx], score, homeScore };
  });
}

/**
 * Project an arbitrary 256-D latent point into 2D constellation coordinates
 * via softmax-weighted barycentric average of its top-K nearest catalog songs.
 */
export function projectVectorTo2D(
  vec: ArrayLike<number>,
  embeddings: Float32Array,
  songs: Song[],
  dim: number,
  k = 12,
): { x: number; y: number } {
  const n = songs.length;
  if (n === 0) return { x: 0, y: 0 };

  // Track top-K highest cosine similarities
  const bestIdx = new Int32Array(k).fill(-1);
  const bestVal = new Float32Array(k).fill(-2);

  for (let i = 0; i < n; i++) {
    const base = i * dim;
    let s = 0;
    for (let j = 0; j < dim; j++) {
      s += vec[j] * embeddings[base + j];
    }
    if (s > bestVal[k - 1]) {
      let pos = k - 1;
      while (pos > 0 && s > bestVal[pos - 1]) {
        bestVal[pos] = bestVal[pos - 1];
        bestIdx[pos] = bestIdx[pos - 1];
        pos--;
      }
      bestVal[pos] = s;
      bestIdx[pos] = i;
    }
  }

  const maxS = bestVal[0];
  let wSum = 0;
  let x = 0;
  let y = 0;
  for (let i = 0; i < k; i++) {
    if (bestIdx[i] < 0) continue;
    const w = Math.exp((bestVal[i] - maxS) * 14);
    wSum += w;
    x += w * songs[bestIdx[i]].x;
    y += w * songs[bestIdx[i]].y;
  }
  return wSum > 0 ? { x: x / wSum, y: y / wSum } : { x: 0, y: 0 };
}

/** Inverse map click: blend the 256-D vectors of songs closest to (mapX, mapY). */
export function vectorFrom2DClick(
  mapX: number,
  mapY: number,
  embeddings: Float32Array,
  songs: Song[],
  dim: number,
  k = 6,
): Float32Array {
  const n = songs.length;
  const dists: { idx: number; d2: number }[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const dx = songs[i].x - mapX;
    const dy = songs[i].y - mapY;
    dists[i] = { idx: i, d2: dx * dx + dy * dy };
  }
  dists.sort((a, b) => a.d2 - b.d2);
  const top = dists.slice(0, Math.min(k, n));
  const out = new Float32Array(dim);
  for (const { idx, d2 } of top) {
    const w = 1 / (d2 + 0.0015);
    const base = idx * dim;
    for (let j = 0; j < dim; j++) {
      out[j] += w * embeddings[base + j];
    }
  }
  return normalize(out);
}
