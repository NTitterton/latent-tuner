"""Unit tests for public dataset normalization and Int8 embedding quantization."""

from __future__ import annotations

import numpy as np

from latent_tuner.export_web import dequantize_embeddings_int8, quantize_embeddings_int8
from latent_tuner.listenbrainz import compute_personal_bridge_artists, normalize_track_title
from latent_tuner.public_data import normalize_artist_name


def test_normalize_artist_name() -> None:
    assert normalize_artist_name("The Beatles") == "beatles"
    assert normalize_artist_name("Björk (Live)") == "bjork"
    assert normalize_artist_name("  Daft   Punk!! ") == "daft punk"


def test_normalize_track_title_and_bridges() -> None:
    assert normalize_track_title("Money Trees (feat. Jay Rock) [Remastered]") == "money trees"
    lb_mock = {
        "artistDisplay": {"a1": "Artist 1", "a2": "Artist 2", "b1": "Bridge 1", "b2": "Bridge 2"},
        "artistUserDf": {"a1": 5, "a2": 5, "b1": 4, "b2": 100},
        "users": [
            {"userId": f"u{i}", "artists": [{"artist": "a1", "weight": 10}, {"artist": "b1", "weight": 8}]}
            for i in range(4)
        ],
    }
    bridges = compute_personal_bridge_artists(lb_mock, {"a1", "a2"}, top_k=10, min_co_users=3)
    assert len(bridges) == 1
    assert bridges[0]["artistNorm"] == "b1"
    assert bridges[0]["coUsers"] == 4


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
