"""Export compact quantized 256-D embeddings and catalog metadata for the browser."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np


def quantize_embeddings_int8(vecs: np.ndarray) -> bytes:
    """Pack L2-normalized Float32 embeddings [N, D] into compact Int8 binary format.

    Binary layout (little-endian):
      - header: uint32 N, uint32 D (8 bytes)
      - scales: float32[N] (4 * N bytes) — max abs value per vector
      - data:   int8[N * D] (N * D bytes)
    """
    if vecs.ndim != 2:
        raise ValueError(f"Expected 2D array, got {vecs.shape}")
    n, d = vecs.shape
    scales = np.max(np.abs(vecs), axis=1).astype(np.float32)
    scales = np.where(scales < 1e-8, 1.0, scales)
    q = np.clip(np.round((vecs / scales[:, None]) * 127.0), -127, 127).astype(np.int8)
    header = struct.pack("<II", n, d)
    return header + scales.tobytes() + q.tobytes()


def dequantize_embeddings_int8(blob: bytes) -> np.ndarray:
    """Unpack Int8 binary embeddings back to unit-normalized Float32 [N, D]."""
    n, d = struct.unpack("<II", blob[:8])
    scales_end = 8 + 4 * n
    scales = np.frombuffer(blob[8:scales_end], dtype=np.float32)
    q = np.frombuffer(blob[scales_end:], dtype=np.int8).reshape(n, d)
    vecs = q.astype(np.float32) * (scales[:, None] / 127.0)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    return vecs / norms


def export_web_bundle(
    artifacts_dir: Path = Path("artifacts"),
    out_dir: Path = Path("web/public/catalog"),
) -> dict[str, Any]:
    """Export songs.json, space.json, and embeddings.i8 into web/public/catalog."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vecs = np.load(artifacts_dir / "song_embeddings.npy").astype(np.float32)
    blob = quantize_embeddings_int8(vecs)

    emb_path = out_dir / "embeddings.i8"
    emb_path.write_bytes(blob)

    songs_text = (artifacts_dir / "songs_enriched.json").read_text(encoding="utf-8")
    space_text = (artifacts_dir / "space.json").read_text(encoding="utf-8")

    # Compact minified JSON for fast transfer
    songs_data = json.loads(songs_text)
    space_data = json.loads(space_text)
    songs_path = out_dir / "songs.json"
    space_path = out_dir / "space.json"
    songs_path.write_text(json.dumps(songs_data, separators=(",", ":")), encoding="utf-8")
    space_path.write_text(json.dumps(space_data, separators=(",", ":")), encoding="utf-8")

    # Verify round-trip fidelity
    reconstructed = dequantize_embeddings_int8(blob)
    mean_cos = float(np.mean(np.sum(vecs * reconstructed, axis=1)))

    return {
        "outDir": str(out_dir),
        "numSongs": int(vecs.shape[0]),
        "dim": int(vecs.shape[1]),
        "embeddingsBytes": len(blob),
        "songsBytes": songs_path.stat().st_size,
        "spaceBytes": space_path.stat().st_size,
        "roundTripMeanCosine": round(mean_cos, 6),
    }
