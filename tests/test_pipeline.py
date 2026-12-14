"""Unit tests for public dataset normalization and Int8 embedding quantization."""

from __future__ import annotations

import numpy as np

from latent_tuner.export_web import dequantize_embeddings_int8, quantize_embeddings_int8
from latent_tuner.public_data import normalize_artist_name


def test_normalize_artist_name() -> None:
    assert normalize_artist_name("The Beatles") == "beatles"
    assert normalize_artist_name("Björk (Live)") == "bjork"
    assert normalize_artist_name("  Daft   Punk!! ") == "daft punk"


def test_int8_quantization_round_trip_high_fidelity() -> None:
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((200, 256)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    blob = quantize_embeddings_int8(vecs)
    reconstructed = dequantize_embeddings_int8(blob)

    assert reconstructed.shape == (200, 256)
    norms = np.linalg.norm(reconstructed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    cos_sims = np.sum(vecs * reconstructed, axis=1)
    assert float(np.mean(cos_sims)) > 0.999
    assert float(np.min(cos_sims)) > 0.998
