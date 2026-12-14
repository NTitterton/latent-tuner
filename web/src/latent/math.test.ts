import { describe, expect, it } from 'vitest';
import {
  antipode,
  centroid,
  cosineAngleDeg,
  dot,
  normalize,
  orthogonalPerturb,
  perturb,
  projectVectorTo2D,
  rankCatalog,
  repel,
  slerp,
  steerAlongAxis,
  unpackEmbeddingsInt8,
  vectorArithmetic,
} from './math';
import type { Song } from '../types';

function seededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

describe('256-D latent hypersphere math', () => {
  it('normalizes vectors to exact unit length', () => {
    const v = normalize([3, 4, 0, 0]);
    expect(Math.abs(dot(v, v) - 1)).toBeLessThan(1e-6);
    expect(v[0]).toBeCloseTo(0.6, 5);
    expect(v[1]).toBeCloseTo(0.8, 5);
  });

  it('antipode produces cosine -1 and angle 180 deg', () => {
    const u = normalize([1, -2, 3, 4]);
    const opp = antipode(u);
    expect(dot(u, opp)).toBeCloseTo(-1, 5);
    expect(cosineAngleDeg(u, opp)).toBeCloseTo(180, 1);
  });

  it('orthogonalPerturb moves by exact angular distance on hypersphere', () => {
    const rng = seededRng(42);
    const u = normalize(Array.from({ length: 256 }, () => rng() - 0.5));
    const angle = Math.PI / 6; // 30 degrees
    const moved = orthogonalPerturb(u, angle, rng);
    expect(Math.abs(dot(moved, moved) - 1)).toBeLessThan(1e-5);
    expect(cosineAngleDeg(u, moved)).toBeCloseTo(30, 2);
  });

  it('perturb scales displacement monotonically with epsilon', () => {
    const rng1 = seededRng(99);
    const rng2 = seededRng(99);
    const u = normalize(Array.from({ length: 256 }, (_, i) => (i === 0 ? 1 : 0)));
    const small = perturb(u, 0.05, rng1);
    const large = perturb(u, 0.5, rng2);
    expect(dot(u, small)).toBeGreaterThan(dot(u, large));
  });

  it('slerp interpolates endpoints and exact geodesic midpoint', () => {
    const a = normalize([1, 0, 0, 0]);
    const b = normalize([0, 1, 0, 0]);
    expect(dot(slerp(a, b, 0), a)).toBeCloseTo(1, 5);
    expect(dot(slerp(a, b, 1), b)).toBeCloseTo(1, 5);
    const mid = slerp(a, b, 0.5);
    expect(cosineAngleDeg(a, mid)).toBeCloseTo(45, 2);
    expect(cosineAngleDeg(b, mid)).toBeCloseTo(45, 2);
  });

  it('steerAlongAxis, repel, vectorArithmetic, and centroid stay unit-norm', () => {
    const u = normalize([1, 0, 0, 0]);
    const axis = normalize([0, 1, 0, 0]);
    const steered = steerAlongAxis(u, axis, 0.4);
    expect(dot(steered, axis)).toBeGreaterThan(0.3);
    expect(dot(steered, steered)).toBeCloseTo(1, 5);

    const repelled = repel(steered, axis, 0.5);
    expect(dot(repelled, axis)).toBeLessThan(dot(steered, axis));

    const alch = vectorArithmetic(u, [0, 0, 1, 0], [1, 0, 0, 0], 0.5);
    expect(dot(alch, [0, 0, 1, 0])).toBeGreaterThan(0.4);

    const c = centroid([u, axis]);
    expect(cosineAngleDeg(c, u)).toBeCloseTo(45, 2);
  });

  it('unpacks binary Int8 embeddings and ranks catalog with discoverOnly filter', () => {
    const dim = 4;
    const n = 3;
    const buf = new ArrayBuffer(8 + n * 4 + n * dim);
    const dv = new DataView(buf);
    dv.setUint32(0, n, true);
    dv.setUint32(4, dim, true);
    const scales = new Float32Array(buf, 8, n);
    scales.set([1, 1, 1]);
    const q = new Int8Array(buf, 8 + n * 4, n * dim);
    q.set([
      127, 0, 0, 0, // song 0: aligned with [1,0,0,0] (in library)
      100, 78, 0, 0, // song 1: close new song
      0, 0, 127, 0, // song 2: orthogonal new song
    ]);

    const unpacked = unpackEmbeddingsInt8(buf);
    expect(unpacked.numSongs).toBe(3);
    expect(unpacked.dim).toBe(4);

    const songs: Song[] = [
      { id: 0, videoId: 'v0', title: 'S0', artist: 'A', album: '', durationSec: 180, year: 2020, thumb: '', tags: [], cluster: 0, x: -0.5, y: 0, inLibrary: true, isLiked: true },
      { id: 1, videoId: 'v1', title: 'S1', artist: 'B', album: '', durationSec: 180, year: 2021, thumb: '', tags: [], cluster: 0, x: 0.5, y: 0.2, inLibrary: false, isLiked: false },
      { id: 2, videoId: 'v2', title: 'S2', artist: 'C', album: '', durationSec: 180, year: 2022, thumb: '', tags: [], cluster: 1, x: 0.8, y: -0.8, inLibrary: false, isLiked: false },
    ];

    const u = new Float32Array([1, 0, 0, 0]);
    const allRanked = rankCatalog(u, u, unpacked.embeddings, songs, dim, { discoverOnly: false });
    expect(allRanked[0].song.videoId).toBe('v0');

    const discoverRanked = rankCatalog(u, u, unpacked.embeddings, songs, dim, { discoverOnly: true });
    expect(discoverRanked.map((r) => r.song.videoId)).toEqual(['v1', 'v2']);

    const newArtistsRanked = rankCatalog(u, u, unpacked.embeddings, songs, dim, {
      newArtistsOnly: true,
      knownArtists: new Set(['a', 'b']),
    });
    expect(newArtistsRanked.map((r) => r.song.videoId)).toEqual(['v2']);

    const pos = projectVectorTo2D(u, unpacked.embeddings, songs, dim, 2);
    expect(pos.x).toBeLessThan(0.2);
  });
});
