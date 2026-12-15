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


def test_v3_song_graph_and_hard_neg_infonce() -> None:
    import torch

    from latent_tuner.train_v3 import _hard_neg_infonce, build_normalized_song_graph

    adj = build_normalized_song_graph(
        num_songs=6,
        co_pairs=[(0, 1), (1, 2), (2, 0), (3, 4)],
        users_train=[{"id": "u1", "source": "listenbrainz", "items": [(0, 2.0), (1, 1.5), (3, 1.0)]}],
    )
    assert adj.shape == (6, 6)
    x = torch.randn(6, 16)
    out = torch.sparse.mm(adj, x)
    assert out.shape == (6, 16)
    assert torch.isfinite(out).all()

    u = torch.nn.functional.normalize(torch.randn(8, 16), p=2, dim=-1)
    p = torch.nn.functional.normalize(torch.randn(8, 16), p=2, dim=-1)
    negs = torch.nn.functional.normalize(torch.randn(32, 16), p=2, dim=-1)
    loss = _hard_neg_infonce(u, p, negs, torch.tensor(12.0), hard_beta=0.3)
    assert torch.isfinite(loss) and float(loss) > 0.0


def test_ast_sonic_scores_scale_invariant_and_distinct():
    from latent_tuner.ast_sonic_axes import AST_SONIC_AXES, compute_ast_sonic_scores

    rng = np.random.default_rng(7)
    n, d = 40, 16
    raw = rng.standard_normal((n, d)).astype(np.float32)
    unit = raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8)
    mask = np.ones(n, dtype=bool)
    mask[:5] = False

    labels = sorted({lbl for _, _, terms in AST_SONIC_AXES for lbl, _ in terms})
    id2label = {i: lbl for i, lbl in enumerate(labels)}
    head = {
        "ln_w": np.ones(d, dtype=np.float32),
        "ln_b": np.zeros(d, dtype=np.float32),
        "dense_w": rng.standard_normal((len(labels), d)).astype(np.float32) * 0.25,
        "dense_b": np.zeros(len(labels), dtype=np.float32),
    }

    s_raw = compute_ast_sonic_scores(raw, mask, id2label, head)
    s_unit = compute_ast_sonic_scores(unit, mask, id2label, head)
    assert s_raw.shape == (n, len(AST_SONIC_AXES))
    assert np.allclose(s_raw[~mask], 0.0)
    # LayerNorm(x / ||x||) == LayerNorm(x)
    assert np.allclose(s_raw, s_unit, atol=1e-4)
    # Axes should not collapse to identical columns
    corr = np.corrcoef(s_unit[mask].T)
    off_diag = corr[~np.eye(len(AST_SONIC_AXES), dtype=bool)]
    assert float(np.max(np.abs(off_diag))) < 0.99
