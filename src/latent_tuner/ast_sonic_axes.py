"""Compute true acoustic sonic steering axes from saved 768-D MIT/AST embeddings.

Because AST's pretrained AudioSet-527 classification head begins with LayerNorm(768),
which is mathematically scale-invariant (LayerNorm(x / ||x||) == LayerNorm(x)),
passing L2-normalized AST pooler embeddings through the pretrained classifier head
recovers exact 527-class AudioSet acoustic probabilities without re-decoding audio.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

AST_HF_BASE = "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/resolve/main"

# Acoustic axes defined as signed linear combinations of exact AudioSet-527 classes
AST_SONIC_AXES: list[tuple[str, str, list[tuple[str, float]]]] = [
    (
        "sonic_acoustic",
        "Warm & Acoustic",
        [
            ("Acoustic guitar", 1.5),
            ("Folk music", 1.2),
            ("Plucked string instrument", 0.8),
            ("Electronic music", -0.8),
            ("Synthesizer", -0.7),
            ("Heavy metal", -0.7),
        ],
    ),
    (
        "sonic_aggressive",
        "Heavy & Distorted",
        [
            ("Heavy metal", 1.5),
            ("Distortion", 1.2),
            ("Punk rock", 0.8),
            ("Electric guitar", 0.5),
            ("Acoustic guitar", -0.8),
            ("Piano", -0.7),
            ("Tender music", -0.6),
        ],
    ),
    (
        "sonic_chill",
        "Chill & Ambient",
        [
            ("Ambient music", 1.4),
            ("Tender music", 1.0),
            ("Lullaby", 0.8),
            ("Heavy metal", -1.0),
            ("Drum and bass", -0.9),
            ("Exciting music", -0.7),
        ],
    ),
    (
        "sonic_energetic",
        "High Energy & Electronic",
        [
            ("Electronic music", 1.2),
            ("Drum and bass", 1.1),
            ("Exciting music", 1.0),
            ("Electronic dance music", 0.8),
            ("Tender music", -0.8),
            ("Ambient music", -0.7),
            ("Acoustic guitar", -0.6),
        ],
    ),
    (
        "sonic_orchestral",
        "Piano & Orchestral",
        [
            ("Piano", 1.4),
            ("Orchestra", 1.4),
            ("Classical music", 1.0),
            ("Violin, fiddle", 0.6),
            ("Heavy metal", -0.8),
            ("Hip hop music", -0.8),
            ("Drum and bass", -0.7),
        ],
    ),
    (
        "sonic_melancholic",
        "Sad & Melancholic",
        [
            ("Sad music", 1.6),
            ("Tender music", 0.9),
            ("Happy music", -1.2),
            ("Exciting music", -0.7),
        ],
    ),
    (
        "sonic_bright",
        "Bright & Upbeat",
        [
            ("Happy music", 1.6),
            ("Pop music", 0.7),
            ("Sad music", -1.2),
            ("Heavy metal", -0.8),
            ("Scary music", -0.7),
        ],
    ),
    (
        "sonic_instrumental",
        "Purely Instrumental",
        [
            ("Singing", -1.8),
            ("Vocal music", -1.2),
            ("Piano", 0.6),
            ("Orchestra", 0.6),
            ("Synthesizer", 0.5),
            ("Ambient music", 0.5),
        ],
    ),
]


def _slerp_np(u0: np.ndarray, u1: np.ndarray, t: float) -> np.ndarray:
    c = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    om = math.acos(c)
    v = (1.0 - t) * u0 + t * u1 if om < 1e-4 else (math.sin((1.0 - t) * om) * u0 + math.sin(t * om) * u1) / math.sin(om)
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def fetch_ast_classifier_head(cache_path: Path) -> tuple[dict[int, str], dict[str, np.ndarray]]:
    """Fetch only the 1.6 MB AudioSet-527 classifier head via HTTP Range requests (cached locally)."""
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        id2label = json.loads(str(data["id2label_json"].item()))
        tensors = {k: data[k] for k in ("ln_w", "ln_b", "dense_w", "dense_b")}
        return {int(k): v for k, v in id2label.items()}, tensors

    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        cfg = client.get(f"{AST_HF_BASE}/config.json").json()
        id2label = {int(k): v for k, v in cfg["id2label"].items()}

        r0 = client.get(f"{AST_HF_BASE}/model.safetensors", headers={"Range": "bytes=0-65535"})
        hdr_len = struct.unpack("<Q", r0.content[:8])[0]
        hdr_bytes = r0.content[8 : 8 + hdr_len]
        if len(hdr_bytes) < hdr_len:
            r_more = client.get(f"{AST_HF_BASE}/model.safetensors", headers={"Range": f"bytes=8-{8 + hdr_len - 1}"})
            hdr_bytes = r_more.content
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        data_start = 8 + hdr_len

        mapping = {
            "ln_w": "classifier.layernorm.weight",
            "ln_b": "classifier.layernorm.bias",
            "dense_w": "classifier.dense.weight",
            "dense_b": "classifier.dense.bias",
        }
        tensors: dict[str, np.ndarray] = {}
        for short_k, hf_k in mapping.items():
            info = hdr[hf_k]
            s, e = info["data_offsets"]
            rk = client.get(
                f"{AST_HF_BASE}/model.safetensors",
                headers={"Range": f"bytes={data_start + s}-{data_start + e - 1}"},
            )
            tensors[short_k] = np.frombuffer(rk.content, dtype=np.float32).reshape(info["shape"]).copy()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        id2label_json=json.dumps(id2label),
        ln_w=tensors["ln_w"],
        ln_b=tensors["ln_b"],
        dense_w=tensors["dense_w"],
        dense_b=tensors["dense_b"],
    )
    return id2label, tensors


def compute_ast_sonic_scores(
    ast_embeddings: np.ndarray,
    audio_mask: np.ndarray,
    id2label: dict[int, str],
    head: dict[str, np.ndarray],
) -> np.ndarray:
    """Compute standardized composite acoustic axis scores [N, num_axes] from AST embeddings."""
    label_to_id = {v: k for k, v in id2label.items()}
    n = ast_embeddings.shape[0]
    scores = np.zeros((n, len(AST_SONIC_AXES)), dtype=np.float32)
    if not audio_mask.any():
        return scores

    with torch.no_grad():
        x = torch.from_numpy(ast_embeddings[audio_mask].astype(np.float32))
        x = torch.nn.functional.layer_norm(
            x,
            (x.shape[-1],),
            torch.from_numpy(head["ln_w"]),
            torch.from_numpy(head["ln_b"]),
            eps=1e-12,
        )
        logits = (x @ torch.from_numpy(head["dense_w"]).T + torch.from_numpy(head["dense_b"])).numpy()

    # Standardize each AudioSet class logit across the embedded music catalog (so rare classes have equal scale)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    # Log-odds / rank-safe z-score on logits
    z_logits = (logits - logits.mean(axis=0, keepdims=True)) / (logits.std(axis=0, keepdims=True) + 1e-6)
    z_probs = (probs - probs.mean(axis=0, keepdims=True)) / (probs.std(axis=0, keepdims=True) + 1e-6)
    z_comb = 0.5 * z_logits + 0.5 * z_probs

    emb_idx = np.where(audio_mask)[0]
    for j, (_aid, _name, terms) in enumerate(AST_SONIC_AXES):
        acc = np.zeros(len(emb_idx), dtype=np.float32)
        for lbl, w in terms:
            cid = label_to_id.get(lbl)
            if cid is not None:
                acc += float(w) * z_comb[:, cid]
        acc = (acc - acc.mean()) / (acc.std() + 1e-6)
        scores[emb_idx, j] = acc
    return scores


def rebuild_audio_axes_in_artifacts(
    artifacts_dir: Path = Path("artifacts"),
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
) -> dict[str, Any]:
    """Replace space.json audio conceptAxes & evalAudioSteeringCalibration using exact AST AudioSet-527 scores."""
    songs_exp = json.loads((artifacts_dir / "songs_enriched.json").read_text(encoding="utf-8"))
    space = json.loads((artifacts_dir / "space.json").read_text(encoding="utf-8"))
    eval_report = json.loads((artifacts_dir / "eval_report.json").read_text(encoding="utf-8"))
    song_vecs = np.load(artifacts_dir / "song_embeddings.npy").astype(np.float32)
    home_vec = np.array(space["homeVector"], dtype=np.float32)

    ytm_songs = json.loads((raw_dir / "ytm_catalog.json").read_text(encoding="utf-8"))["songs"]
    full_vid_to_idx = {s["videoId"]: i for i, s in enumerate(ytm_songs)}

    ast_full = np.load(artifacts_dir / "audio_v3" / "ast_embeddings.npy")
    mask_full = np.load(artifacts_dir / "audio_v3" / "audio_mask.npy")
    id2label, head = fetch_ast_classifier_head(artifacts_dir / "audio_v3" / "ast_audioset_head.npz")
    full_scores = compute_ast_sonic_scores(ast_full, mask_full, id2label, head)

    # Align to exported 26,000 songs
    n_exp = len(songs_exp)
    exp_mask = np.zeros(n_exp, dtype=bool)
    exp_scores = np.zeros((n_exp, len(AST_SONIC_AXES)), dtype=np.float32)
    for i, s in enumerate(songs_exp):
        fi = full_vid_to_idx.get(s["videoId"])
        if fi is not None and mask_full[fi]:
            exp_mask[i] = True
            exp_scores[i] = full_scores[fi]

    emb_idx = np.where(exp_mask)[0]
    new_audio_axes: list[dict[str, Any]] = []
    audio_bench: dict[str, dict[str, float]] = {}

    for j, (aid, label, _terms) in enumerate(AST_SONIC_AXES):
        vals = exp_scores[emb_idx, j]
        hi_thr = float(np.percentile(vals, 88))
        lo_thr = float(np.percentile(vals, 25))
        pos_m = emb_idx[vals >= hi_thr]
        neg_m = emb_idx[vals <= lo_thr]

        X_bin = np.concatenate([song_vecs[pos_m], song_vecs[neg_m]], axis=0)
        y_bin = np.concatenate([np.ones(len(pos_m), dtype=np.int32), np.zeros(len(neg_m), dtype=np.int32)])
        # Held-out 20% split for honest probe AUC
        rng = np.random.default_rng(seed + j)
        perm = rng.permutation(len(y_bin))
        split = int(0.8 * len(y_bin))
        tr_p, va_p = perm[:split], perm[split:]
        clf_eval = LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
        clf_eval.fit(X_bin[tr_p], y_bin[tr_p])
        val_auc = float(roc_auc_score(y_bin[va_p], clf_eval.predict_proba(X_bin[va_p])[:, 1]))

        clf = LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
        clf.fit(X_bin, y_bin)
        w_vec = clf.coef_[0].astype(np.float32)
        w_vec /= np.linalg.norm(w_vec) + 1e-8

        # Manifold centroid of top-180 highest-scoring audio-verified tracks in S^255
        probs_pos = clf.predict_proba(song_vecs[pos_m])[:, 1]
        # Combine acoustic score + manifold consistency so centroid sits cleanly on the real song manifold
        rank_score = 0.6 * (exp_scores[pos_m, j] / (exp_scores[pos_m, j].max() + 1e-6)) + 0.4 * probs_pos
        top_pos = pos_m[np.argsort(-rank_score)[:180]]
        cent_pos = song_vecs[top_pos].mean(axis=0)
        cent_pos /= np.linalg.norm(cent_pos) + 1e-8
        top_ex = np.argsort(-(song_vecs @ cent_pos))[:4]

        new_audio_axes.append(
            {
                "id": aid,
                "name": f"Audio: {label}",
                "kind": "audio",
                "auc": round(val_auc, 3),
                "count": int(len(pos_m)),
                "examples": [f"{songs_exp[int(i)]['title']} — {songs_exp[int(i)]['artist']}" for i in top_ex],
                "vector": [round(float(x), 5) for x in w_vec],
                "centroid": [round(float(x), 5) for x in cent_pos],
            }
        )

        # Measure real AudioSet z-score shift at 55% geodesic blend from Home
        shifted55 = _slerp_np(home_vec, cent_pos, 0.55)
        top10_aud = emb_idx[np.argsort(-(song_vecs[emb_idx] @ shifted55))[:10]]
        home10_aud = emb_idx[np.argsort(-(song_vecs[emb_idx] @ home_vec))[:10]]
        audio_bench[aid] = {
            "homeMeanZ": round(float(exp_scores[home10_aud, j].mean()), 2),
            "steered55MeanZ": round(float(exp_scores[top10_aud, j].mean()), 2),
            "auc": round(val_auc, 3),
        }

    # Replace audio axes in space.json & eval_report.json while keeping genre axes untouched
    genre_axes = [a for a in space.get("conceptAxes", []) if a.get("kind") != "audio"]
    space["conceptAxes"] = genre_axes + new_audio_axes
    eval_report["evalAudioSteeringCalibration"] = audio_bench
    space["metrics"] = eval_report

    (artifacts_dir / "space.json").write_text(json.dumps(space), encoding="utf-8")
    (artifacts_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    return {"audioAxes": len(new_audio_axes), "calibration": audio_bench}
