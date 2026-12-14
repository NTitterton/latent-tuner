"""Train and evaluate the 256-D joint user-song two-tower contrastive neural embedder."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score

from latent_tuner.public_data import normalize_artist_name

# High-level semantic steering concepts mapped to matching tag keywords
CONCEPT_DEFINITIONS: list[tuple[str, str, set[str]]] = [
    ("vocaloid", "Vocaloid & UTAU", {"vocaloid_utau", "vocaloid", "utau", "j-pop", "anime"}),
    ("electronic", "Electronic & Synth", {"electronic", "synthwave", "house_techno", "electronica", "idm", "techno", "house", "synthpop", "dance"}),
    ("breakcore", "Breakcore & DnB", {"breakcore_dnb", "drum and bass", "dnb", "jungle", "breakcore", "breaks"}),
    ("hyperpop", "Hyperpop & Glitch", {"hyperpop_glitch", "hyperpop", "glitch", "experimental", "avant-garde"}),
    ("ambient", "Ambient & Chill", {"ambient", "lofi_chill", "chillout", "downtempo", "lo-fi", "ambient pop", "minimal"}),
    ("indie", "Indie & Alternative", {"indie_rock", "alternative", "indie", "indie rock", "alternative rock", "indie pop", "britpop"}),
    ("shoegaze", "Shoegaze & Dreamy", {"shoegaze_dream", "post_rock", "shoegaze", "dream pop", "post-rock", "ethereal", "psychedelic"}),
    ("rock", "Classic & Heavy Rock", {"classic_rock", "punk", "rock", "classic rock", "hard rock", "post-punk", "grunge"}),
    ("metal", "Metal & Aggressive", {"metal", "heavy metal", "progressive metal", "thrash metal", "death metal", "black metal", "metalcore"}),
    ("hiphop", "Hip-Hop & Rap", {"hip_hop", "hip-hop", "hip hop", "rap", "underground hip-hop", "boom bap"}),
    ("jazz_soul", "Jazz, Funk & Soul", {"jazz", "rnb_soul", "funk_disco", "bossa_latin", "blues", "soul", "funk", "rnb", "neo-soul", "bossa nova"}),
    ("classical", "Classical & Piano", {"classical", "piano", "instrumental", "orchestral", "contemporary classical", "cello", "violin"}),
    ("folk", "Folk & Acoustic", {"folk_acoustic", "country_americana", "folk", "acoustic", "singer-songwriter", "country", "americana"}),
    ("soundtrack", "Soundtrack & VGM", {"soundtrack_vgm", "soundtrack", "video game", "ost", "score", "cinematic"}),
    ("jpop_city", "J-Pop & City Pop", {"kpop_jpop", "japanese", "j-pop", "city pop", "k-pop", "shibuya-kei"}),
    ("math_rock", "Math Rock & Intricate", {"math_rock", "math rock", "progressive rock", "prog rock", "emo", "midwest emo"}),
]

TAG_PRETTY_NAMES: dict[str, str] = {
    "vocaloid_utau": "Vocaloid / UTAU",
    "hyperpop_glitch": "Hyperpop / Glitch",
    "breakcore_dnb": "Breakcore / DnB",
    "house_techno": "House / Techno",
    "synthwave": "Synthwave",
    "electronic": "Electronic",
    "ambient": "Ambient",
    "lofi_chill": "Lo-Fi / Chill",
    "indie_rock": "Indie Rock",
    "alternative": "Alternative",
    "classic_rock": "Classic Rock",
    "metal": "Metal",
    "punk": "Punk",
    "hip_hop": "Hip-Hop",
    "rnb_soul": "R&B / Soul",
    "funk_disco": "Funk / Disco",
    "jazz": "Jazz",
    "bossa_latin": "Bossa / Latin",
    "classical": "Classical",
    "folk_acoustic": "Folk / Acoustic",
    "country_americana": "Country / Americana",
    "pop": "Pop",
    "shoegaze_dream": "Shoegaze / Dream Pop",
    "post_rock": "Post-Rock",
    "math_rock": "Math Rock",
    "afrobeat_world": "Afrobeat / Global",
    "soundtrack_vgm": "Soundtrack / VGM",
    "blues": "Blues",
    "kpop_jpop": "J-Pop / K-Pop",
}


def _pretty_tag(tag: str) -> str:
    if tag in TAG_PRETTY_NAMES:
        return TAG_PRETTY_NAMES[tag]
    return tag.replace("_", " ").title()


@dataclass
class TrainConfig:
    raw_dir: Path = Path("data/raw")
    public_dir: Path = Path("data/public")
    artifacts_dir: Path = Path("artifacts")
    epochs: int = 45
    dim: int = 256
    batch_size: int = 256
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    seed: int = 42


class JointLatentEmbedder(nn.Module):
    """Two-tower hybrid neural embedder projecting songs and users onto S^(dim-1)."""

    def __init__(
        self,
        num_songs: int,
        num_artists: int,
        content_dim: int,
        num_tags: int,
        dim: int = 256,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.content_net = nn.Sequential(
            nn.Linear(content_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(dim, dim),
        )
        self.artist_emb = nn.Embedding(num_artists, 128)
        self.artist_proj = nn.Linear(128, dim)
        self.song_res = nn.Embedding(num_songs, dim)
        self.res_drop = nn.Dropout(0.45)
        nn.init.normal_(self.artist_emb.weight, std=0.05)
        nn.init.normal_(self.song_res.weight, std=0.01)

        self.song_refine = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # Attention-pooled residual User Tower (operates directly on song vectors)
        self.user_attn = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.user_mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim, dim),
        )

        # Auxiliary linear tag head to keep semantic axes smooth and linear
        self.tag_head = nn.Linear(dim, num_tags)
        # Learnable log-temperature for InfoNCE
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.09)))

    def encode_songs(
        self,
        song_ids: torch.Tensor,
        artist_ids: torch.Tensor,
        content_feats: torch.Tensor,
    ) -> torch.Tensor:
        h = (
            self.content_net(content_feats)
            + self.artist_proj(self.artist_emb(artist_ids))
            + 0.25 * self.res_drop(self.song_res(song_ids))
        )
        h = h + 0.4 * self.song_refine(h)
        return F.normalize(h, p=2, dim=-1)

    def encode_user_batch(
        self,
        all_song_vecs: torch.Tensor,
        hist_indices: torch.Tensor,
        hist_weights: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode padded batch of user histories [B, L] onto S^(dim-1)."""
        vecs = all_song_vecs[hist_indices]  # [B, L, D]
        attn_logits = self.user_attn(vecs).squeeze(-1) + torch.log(hist_weights.clamp(min=1e-4))
        attn_logits = attn_logits.masked_fill(~hist_mask, -1e9)
        alpha = torch.softmax(attn_logits, dim=-1)
        pooled = torch.sum(vecs * alpha.unsqueeze(-1), dim=1)  # [B, D]
        pooled = F.normalize(pooled, p=2, dim=-1)
        refined = pooled + 0.30 * self.user_mlp(pooled)
        return F.normalize(refined, p=2, dim=-1)


def _symmetric_infonce(
    a: torch.Tensor,
    b: torch.Tensor,
    logit_scale: torch.Tensor,
    false_neg_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = (a @ b.T) * logit_scale
    if false_neg_mask is not None:
        logits = logits.masked_fill(false_neg_mask, -1e4)
    targets = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def _uniformity_loss(vecs: torch.Tensor) -> torch.Tensor:
    sq_dists = torch.pdist(vecs, p=2).pow(2)
    return sq_dists.mul(-2.0).exp().mean().log()


def _eval_ranking(
    user_vec: np.ndarray,
    song_vecs: np.ndarray,
    train_mask_ids: set[int],
    val_ids: set[int],
) -> dict[str, float]:
    """Compute Recall@20, Recall@50, NDCG@20, and MRR excluding training items."""
    if not val_ids:
        return {"recall20": 0.0, "recall50": 0.0, "ndcg20": 0.0, "mrr": 0.0}
    scores = song_vecs @ user_vec
    if train_mask_ids:
        scores = scores.copy()
        scores[list(train_mask_ids)] = -1e9
    order = np.argsort(-scores)

    hits20 = 0
    hits50 = 0
    dcg20 = 0.0
    mrr = 0.0
    for rank, sid in enumerate(order[:200], start=1):
        if int(sid) in val_ids:
            if mrr == 0.0:
                mrr = 1.0 / rank
            if rank <= 20:
                hits20 += 1
                dcg20 += 1.0 / math.log2(rank + 1)
            if rank <= 50:
                hits50 += 1
    ideal_hits = min(len(val_ids), 20)
    idcg20 = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return {
        "recall20": hits20 / len(val_ids),
        "recall50": hits50 / len(val_ids),
        "ndcg20": dcg20 / max(idcg20, 1e-8),
        "mrr": mrr,
    }


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pad_histories(
    histories: list[tuple[list[int], list[float]]],
    max_len: int = 48,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(histories)
    idx = np.zeros((bsz, max_len), dtype=np.int64)
    wts = np.ones((bsz, max_len), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=bool)
    for i, (sids, swts) in enumerate(histories):
        k = min(len(sids), max_len)
        if k == 0:
            continue
        idx[i, :k] = sids[:k]
        wts[i, :k] = swts[:k]
        mask[i, :k] = True
    return (
        torch.tensor(idx, dtype=torch.long, device=device),
        torch.tensor(wts, dtype=torch.float32, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
    )


def _compute_effective_rank(vecs: np.ndarray) -> float:
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    p = (s**2) / np.sum(s**2)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def train_embedder(cfg: TrainConfig) -> dict[str, Any]:
    """Full end-to-end data assembly, neural training, evaluation, and interpretability extraction."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    user_lib = json.loads((cfg.raw_dir / "user_library.json").read_text(encoding="utf-8"))
    ytm_cat = json.loads((cfg.raw_dir / "ytm_catalog.json").read_text(encoding="utf-8"))

    public_path = cfg.public_dir / "lastfm_2k.json"
    public_data = (
        json.loads(public_path.read_text(encoding="utf-8"))
        if public_path.exists()
        else {"artistTags": {}, "users": []}
    )
    artist_tags_map: dict[str, list[str]] = public_data.get("artistTags", {})
    lfm_users_raw: list[dict[str, Any]] = public_data.get("users", [])

    songs_raw: list[dict[str, Any]] = ytm_cat["songs"]
    vid_to_idx: dict[str, int] = {s["videoId"]: i for i, s in enumerate(songs_raw)}
    num_songs = len(songs_raw)
    if num_songs < 50:
        raise RuntimeError(f"Catalog too small ({num_songs} songs). Run ingest-ytm first.")

    # Artist index & reverse artist -> song indices
    artist_vocab: dict[str, int] = {}
    song_artist_idx = np.zeros(num_songs, dtype=np.int64)
    artist_to_songs: dict[str, list[int]] = defaultdict(list)

    for i, s in enumerate(songs_raw):
        primary = normalize_artist_name(s["artists"][0] if s.get("artists") else s["artist"])
        if not primary:
            primary = "unknown"
        if primary not in artist_vocab:
            artist_vocab[primary] = len(artist_vocab)
        song_artist_idx[i] = artist_vocab[primary]
        for a in s.get("artists") or [s["artist"]]:
            na = normalize_artist_name(a)
            if na:
                artist_to_songs[na].append(i)

    # Enrich tags for each song (YTM seed tags + Last.fm artist tags + era tag)
    song_tags_list: list[list[str]] = []
    tag_counter: Counter[str] = Counter()
    for s in songs_raw:
        tset: set[str] = set(s.get("seedTags") or [])
        for a in s.get("artists") or [s["artist"]]:
            na = normalize_artist_name(a)
            for lfm_tag in artist_tags_map.get(na, [])[:8]:
                tset.add(lfm_tag)
        yr = s.get("year")
        if isinstance(yr, int) and 1950 <= yr <= 2029:
            tset.add(f"{(yr // 10) * 10}s")
        sorted_tags = sorted(tset)
        song_tags_list.append(sorted_tags)
        for t in sorted_tags:
            tag_counter[t] += 1

    top_tags = [t for t, c in tag_counter.most_common(120) if c >= 5]
    tag_to_col = {t: j for j, t in enumerate(top_tags)}
    tag_matrix = np.zeros((num_songs, max(len(top_tags), 1)), dtype=np.float32)
    for i, tlist in enumerate(song_tags_list):
        for t in tlist:
            if t in tag_to_col:
                tag_matrix[i, tag_to_col[t]] = 1.0

    # Content TF-IDF + SVD features (artist, title, album, tags, duration, year)
    docs: list[str] = []
    for i, s in enumerate(songs_raw):
        tag_tokens = " ".join(f"tag_{t.replace(' ', '_')}" for t in song_tags_list[i])
        artist_tokens = " ".join(
            f"art_{normalize_artist_name(a).replace(' ', '_')}" for a in (s.get("artists") or [])
        )
        text = f"{s['title']} {s['artist']} {s.get('album', '')} {artist_tokens} {artist_tokens} {tag_tokens} {tag_tokens}"
        docs.append(text)

    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tfidf = tfidf.fit_transform(docs)
    svd_dim = min(240, X_tfidf.shape[1] - 1, num_songs - 2)
    svd = TruncatedSVD(n_components=svd_dim, random_state=cfg.seed)
    X_svd = svd.fit_transform(X_tfidf).astype(np.float32)

    # Append normalized numeric features (duration, year)
    durations = np.array([min(s.get("durationSec") or 210, 900) / 300.0 for s in songs_raw], dtype=np.float32)
    years = np.array(
        [((s.get("year") or 2015) - 2000) / 25.0 for s in songs_raw], dtype=np.float32
    )
    content_feats = np.concatenate(
        [X_svd, durations[:, None] * 0.25, years[:, None] * 0.25], axis=1
    )
    # Row-normalize content baseline vectors for fair evaluation comparison
    content_norms = np.linalg.norm(content_feats, axis=1, keepdims=True) + 1e-8
    content_unit = content_feats / content_norms

    # Assemble Nick's personal interaction weights
    nick_weights: dict[int, float] = defaultdict(float)
    liked_set: set[int] = set()
    library_set: set[int] = set()
    for t in user_lib.get("liked", []):
        if (sid := vid_to_idx.get(t["videoId"])) is not None:
            nick_weights[sid] += 3.0
            liked_set.add(sid)
            library_set.add(sid)
    for t in user_lib.get("history", []):
        if (sid := vid_to_idx.get(t["videoId"])) is not None:
            nick_weights[sid] += 1.8
            library_set.add(sid)
    for t in user_lib.get("library", []):
        if (sid := vid_to_idx.get(t["videoId"])) is not None:
            nick_weights[sid] += 1.5
            library_set.add(sid)
    for pl in user_lib.get("playlists", []):
        for vid in pl.get("videoIds", []):
            if (sid := vid_to_idx.get(vid)) is not None:
                nick_weights[sid] += 1.6
                library_set.add(sid)

    # Hold out 20% of Nick's interacted songs for validation
    nick_all_ids = sorted(nick_weights.keys())
    rng = random.Random(cfg.seed)
    nick_shuffled = list(nick_all_ids)
    rng.shuffle(nick_shuffled)
    n_val_nick = max(1, int(0.20 * len(nick_shuffled)))
    nick_val_ids = set(nick_shuffled[:n_val_nick])
    nick_train_items = [(sid, nick_weights[sid]) for sid in nick_shuffled[n_val_nick:]]

    # Build multi-user cohorts:
    # 1) Nick (upweighted slightly via multiple sampling epochs, using train split only!)
    # 2) YouTube Music community playlists (real modern curators!)
    # 3) Last.fm 2K users mapped via artist overlap to playable catalog songs
    users_train: list[dict[str, Any]] = []
    users_val: list[tuple[list[tuple[int, float]], set[int]]] = []

    if len(nick_train_items) >= 4:
        users_train.append({"id": "nick", "source": "nick", "items": nick_train_items})

    # Community playlists as real user profiles
    for pl in ytm_cat.get("communityPlaylists", []):
        sids = [vid_to_idx[v] for v in pl.get("videoIds", []) if v in vid_to_idx]
        sids = list(dict.fromkeys(sids))
        if len(sids) < 6:
            continue
        rng.shuffle(sids)
        if rng.random() < 0.25 and len(sids) >= 10:
            split = max(2, int(0.2 * len(sids)))
            val_s = set(sids[:split])
            tr_items = [(s, 1.0) for s in sids[split:]]
            users_train.append({"id": f"ytm_pl_{pl['id']}", "source": "ytm_pl", "genre": pl.get("genre", ""), "items": tr_items})
            users_val.append((tr_items, val_s))
        else:
            users_train.append({"id": f"ytm_pl_{pl['id']}", "source": "ytm_pl", "genre": pl.get("genre", ""), "items": [(s, 1.0) for s in sids]})

    # Last.fm 2K users mapped to playable songs
    lfm_matched_users = 0
    for u in lfm_users_raw:
        item_w: dict[int, float] = {}
        for entry in u.get("artists", []):
            na = entry["artist"]
            w = math.log1p(float(entry["weight"]))
            matched_songs = artist_to_songs.get(na)
            if not matched_songs:
                continue
            # Sample up to 3 songs per matched artist so prolific artists don't dominate
            for sid in matched_songs[:3]:
                item_w[sid] = max(item_w.get(sid, 0.0), w)
        if len(item_w) < 5:
            continue
        lfm_matched_users += 1
        items = list(item_w.items())
        rng.shuffle(items)
        if rng.random() < 0.20 and len(items) >= 8:
            split = max(2, int(0.2 * len(items)))
            val_s = {s for s, _ in items[:split]}
            tr_items = items[split:]
            users_train.append({"id": u["userId"], "source": "lastfm", "items": tr_items})
            users_val.append((tr_items, val_s))
        else:
            users_train.append({"id": u["userId"], "source": "lastfm", "items": items})

    # Song-song co-occurrence pairs from watch-radio sessions & playlists (excluding Nick's val songs from personal sessions)
    co_pairs: list[tuple[int, int]] = []
    for sess in ytm_cat.get("sessions", []):
        source = str(sess.get("source", ""))
        is_personal = source.startswith(("playlist:", "radio_user:"))
        sids = [
            vid_to_idx[v]
            for v in sess.get("videoIds", [])
            if v in vid_to_idx and not (is_personal and vid_to_idx[v] in nick_val_ids)
        ]
        n = len(sids)
        if n < 2:
            continue
        # Connect each song to its seed (index 0) and nearby window neighbors
        for i in range(n):
            a = sids[i]
            for j in range(i + 1, min(i + 5, n)):
                b = sids[j]
                if a != b:
                    co_pairs.append((a, b))
                    if len(co_pairs) >= 120_000:
                        break
            if len(co_pairs) >= 120_000:
                break
    rng.shuffle(co_pairs)

    print(
        f"Dataset ready: {num_songs} songs, {len(artist_vocab)} artists, "
        f"{len(users_train)} training users ({lfm_matched_users} Last.fm matched, "
        f"{sum(1 for u in users_train if u['source'] == 'ytm_pl')} YT Music curators, 1 personal), "
        f"{len(co_pairs)} song-song co-occurrence pairs, {len(top_tags)} tags."
    )

    # Evaluate baselines before training
    nick_train_ids_set = {s for s, _ in nick_train_items}
    # 1. Random baseline
    rand_vecs = np.random.default_rng(cfg.seed).standard_normal((num_songs, cfg.dim)).astype(np.float32)
    rand_vecs /= np.linalg.norm(rand_vecs, axis=1, keepdims=True) + 1e-8
    rand_nick = rand_vecs[list(nick_train_ids_set)].mean(axis=0)
    rand_nick /= np.linalg.norm(rand_nick) + 1e-8
    baseline_random_nick = _eval_ranking(rand_nick, rand_vecs, nick_train_ids_set, nick_val_ids)

    # 2. Content-only baseline (weighted mean of TF-IDF+SVD unit vectors)
    tw = np.array([w for _, w in nick_train_items], dtype=np.float32)
    ts = [s for s, _ in nick_train_items]
    content_nick = (content_unit[ts] * tw[:, None]).sum(axis=0)
    content_nick /= np.linalg.norm(content_nick) + 1e-8
    baseline_content_nick = _eval_ranking(content_nick, content_unit, nick_train_ids_set, nick_val_ids)

    content_cohort_metrics = [
        _eval_ranking(
            (content_unit[[s for s, _ in tr]] * np.array([w for _, w in tr])[:, None]).sum(axis=0)
            / (
                np.linalg.norm(
                    (content_unit[[s for s, _ in tr]] * np.array([w for _, w in tr])[:, None]).sum(axis=0)
                )
                + 1e-8
            ),
            content_unit,
            {s for s, _ in tr},
            vs,
        )
        for tr, vs in users_val
    ]
    baseline_content_cohort = {
        k: float(np.mean([m[k] for m in content_cohort_metrics])) if content_cohort_metrics else 0.0
        for k in ("recall20", "recall50", "ndcg20", "mrr")
    }

    # Train PyTorch 256-D Two-Tower Embedder
    device = _select_device()
    print(
        f"Training {cfg.dim}-D JointLatentEmbedder on {device} for {cfg.epochs} epochs...",
        flush=True,
    )
    model = JointLatentEmbedder(
        num_songs=num_songs,
        num_artists=len(artist_vocab),
        content_dim=content_feats.shape[1],
        num_tags=tag_matrix.shape[1],
        dim=cfg.dim,
    ).to(device)

    all_song_ids_t = torch.arange(num_songs, dtype=torch.long, device=device)
    all_artist_ids_t = torch.tensor(song_artist_idx, dtype=torch.long, device=device)
    all_content_t = torch.tensor(content_feats, dtype=torch.float32, device=device)
    all_tags_t = torch.tensor(tag_matrix, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-4)

    # Separate Nick from cohort users so no user is EVER duplicated in the same minibatch
    nick_user = next((u for u in users_train if u["source"] == "nick"), None)
    cohort_users = [u for u in users_train if u["source"] != "nick"]
    for u in users_train:
        u["item_set"] = {s for s, _ in u["items"]}

    steps_per_epoch = max(35, min(80, len(co_pairs) // cfg.batch_size))
    pair_cursor = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total_us = 0.0
        total_ss = 0.0

        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            logit_scale = model.log_temp.exp().clamp(max=35.0)

            # 1) User-Song masked-history contrastive batch (strictly unique users per batch!)
            include_nick = nick_user is not None and rng.random() < 0.65
            n_cohort = min(cfg.batch_size - (1 if include_nick else 0), len(cohort_users))
            u_batch = rng.sample(cohort_users, k=n_cohort)
            if include_nick and nick_user is not None:
                u_batch.append(nick_user)

            histories: list[tuple[list[int], list[float]]] = []
            pos_songs: list[int] = []
            for u in u_batch:
                items = u["items"]
                pos_idx = rng.randrange(len(items))
                pos_sid = items[pos_idx][0]
                ctx = [items[j] for j in range(len(items)) if j != pos_idx]
                if len(ctx) > 4:
                    keep = max(2, int(len(ctx) * rng.uniform(0.55, 0.90)))
                    ctx = rng.sample(ctx, k=min(keep, 48))
                histories.append(([s for s, _ in ctx], [w for _, w in ctx]))
                pos_songs.append(pos_sid)

            # Build false-negative mask: do not repel user i from song j if song j is in user i's library
            bsz_u = len(u_batch)
            fn_mask_np = np.zeros((bsz_u, bsz_u), dtype=bool)
            for i, u in enumerate(u_batch):
                iset = u["item_set"]
                for j, psid in enumerate(pos_songs):
                    if i != j and psid in iset:
                        fn_mask_np[i, j] = True
            fn_mask = torch.tensor(fn_mask_np, dtype=torch.bool, device=device)

            h_idx, h_wts, h_mask = _pad_histories(histories, max_len=48, device=device)
            pos_t = torch.tensor(pos_songs, dtype=torch.long, device=device)

            # 2) Song-Song co-occurrence InfoNCE batch
            if pair_cursor + cfg.batch_size > len(co_pairs):
                rng.shuffle(co_pairs)
                pair_cursor = 0
            batch_pairs = co_pairs[pair_cursor : pair_cursor + cfg.batch_size]
            pair_cursor += cfg.batch_size
            a_t = torch.tensor([p[0] for p in batch_pairs], dtype=torch.long, device=device)
            b_t = torch.tensor([p[1] for p in batch_pairs], dtype=torch.long, device=device)

            # 3) Tag alignment & uniformity sample indices
            tag_idx = torch.randint(0, num_songs, (min(256, num_songs),), device=device)
            uni_idx = torch.randint(0, num_songs, (min(192, num_songs),), device=device)

            # Encode ONLY the unique songs touched in this minibatch (exact gradients, ~8x faster)
            flat_ids = torch.cat([h_idx.reshape(-1), pos_t, a_t, b_t, tag_idx, uni_idx])
            uniq_ids, inv_idx = torch.unique(flat_ids, return_inverse=True)
            sub_vecs = model.encode_songs(
                uniq_ids,
                all_artist_ids_t[uniq_ids],
                all_content_t[uniq_ids],
            )

            # Unpack local indices back into batch tensors
            n_h = h_idx.numel()
            n_p = pos_t.numel()
            n_a = a_t.numel()
            n_b = b_t.numel()
            n_tag = tag_idx.numel()

            o0 = n_h
            o1 = o0 + n_p
            o2 = o1 + n_a
            o3 = o2 + n_b
            o4 = o3 + n_tag

            h_local = inv_idx[:o0].reshape(h_idx.shape)
            pos_local = inv_idx[o0:o1]
            a_local = inv_idx[o1:o2]
            b_local = inv_idx[o2:o3]
            tag_local = inv_idx[o3:o4]
            uni_local = inv_idx[o4:]

            u_vecs = model.encode_user_batch(sub_vecs, h_local, h_wts, h_mask)
            loss_us = _symmetric_infonce(u_vecs, sub_vecs[pos_local], logit_scale, false_neg_mask=fn_mask)
            loss_ss = _symmetric_infonce(sub_vecs[a_local], sub_vecs[b_local], logit_scale)
            loss_tag = F.binary_cross_entropy_with_logits(
                model.tag_head(sub_vecs[tag_local]), all_tags_t[tag_idx]
            )
            loss_uni = _uniformity_loss(sub_vecs[uni_local])

            loss = loss_us + 0.85 * loss_ss + 0.60 * loss_tag + 0.08 * loss_uni
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_us += float(loss_us.item())
            total_ss += float(loss_ss.item())

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(
                f"  Epoch {epoch:02d}/{cfg.epochs} | loss={total_loss/steps_per_epoch:.4f} "
                f"us={total_us/steps_per_epoch:.4f} ss={total_ss/steps_per_epoch:.4f}",
                flush=True,
            )

    # Extract final normalized embeddings
    model.eval()
    with torch.no_grad():
        song_vecs_t = model.encode_songs(all_song_ids_t, all_artist_ids_t, all_content_t)
        song_vecs = song_vecs_t.cpu().numpy().astype(np.float32)

        def encode_user_np(items: list[tuple[int, float]]) -> np.ndarray:
            if not items:
                v = song_vecs.mean(axis=0)
                return v / (np.linalg.norm(v) + 1e-8)
            ordered = sorted(items, key=lambda x: -x[1])
            h_i, h_w, h_m = _pad_histories(
                [([s for s, _ in ordered], [w for _, w in ordered])],
                max_len=len(ordered),
                device=device,
            )
            uv = model.encode_user_batch(song_vecs_t, h_i, h_w, h_m)[0].cpu().numpy()
            return uv.astype(np.float32)

        # Evaluate trained model on Nick's held-out 20% and multi-user cohort
        nick_eval_vec = encode_user_np(nick_train_items)
        trained_nick_metrics = _eval_ranking(nick_eval_vec, song_vecs, nick_train_ids_set, nick_val_ids)

        trained_cohort_list = [
            _eval_ranking(encode_user_np(tr), song_vecs, {s for s, _ in tr}, vs)
            for tr, vs in users_val
        ]
        trained_cohort_metrics = {
            k: float(np.mean([m[k] for m in trained_cohort_list])) if trained_cohort_list else 0.0
            for k in ("recall20", "recall50", "ndcg20", "mrr")
        }

        # Production home vector uses ALL of Nick's liked + library + history + playlist tracks
        nick_full_items = [(sid, nick_weights[sid]) for sid in nick_all_ids]
        home_vector = encode_user_np(nick_full_items)

        # Encode all real training users to extract diverse Archetypal Listener vectors
        all_user_vecs: list[np.ndarray] = []
        all_user_meta: list[dict[str, Any]] = []
        for u in users_train:
            if u["source"] == "nick":
                continue
            uv = encode_user_np(u["items"])
            all_user_vecs.append(uv)
            all_user_meta.append(u)

    # Check Int8 quantization cosine fidelity
    max_abs = np.max(np.abs(song_vecs), axis=1, keepdims=True) + 1e-8
    q_i8 = np.clip(np.round((song_vecs / max_abs) * 127.0), -127, 127).astype(np.int8)
    deq = q_i8.astype(np.float32) * (max_abs / 127.0)
    deq /= np.linalg.norm(deq, axis=1, keepdims=True) + 1e-8
    quant_cos_err = float(np.mean(1.0 - np.sum(song_vecs * deq, axis=1)))

    # Geometry isotropy metrics
    sample_idx = np.random.default_rng(cfg.seed).choice(num_songs, size=min(1000, num_songs), replace=False)
    sample_sim = song_vecs[sample_idx] @ song_vecs[sample_idx].T
    mean_pairwise_cos = float((sample_sim.sum() - len(sample_idx)) / (len(sample_idx) * (len(sample_idx) - 1)))
    eff_rank = _compute_effective_rank(song_vecs)

    # Top-20 PCA axes with interpretable pole labels
    pca_k = min(20, cfg.dim, num_songs - 1)
    pca = PCA(n_components=pca_k, random_state=cfg.seed)
    proj_pca = pca.fit_transform(song_vecs)
    pca_axes: list[dict[str, Any]] = []
    for k in range(pca_k):
        vec = pca.components_[k].astype(np.float32)
        vec /= np.linalg.norm(vec) + 1e-8
        scores = proj_pca[:, k]
        pos_idx = np.argsort(-scores)[:40]
        neg_idx = np.argsort(scores)[:40]

        def pole_summary(indices: np.ndarray) -> dict[str, Any]:
            tc: Counter[str] = Counter()
            ac: Counter[str] = Counter()
            for idx in indices:
                for t in song_tags_list[int(idx)]:
                    tc[t] += 1
                ac[songs_raw[int(idx)]["artist"]] += 1
            tags = [_pretty_tag(t) for t, _ in tc.most_common(3)]
            artists = [a for a, _ in ac.most_common(3)]
            label = " · ".join(tags[:2]) if tags else (artists[0] if artists else "Pole")
            return {"label": label, "tags": tags, "artists": artists}

        pca_axes.append(
            {
                "id": f"pc{k + 1}",
                "name": f"PC {k + 1}",
                "variance": round(float(pca.explained_variance_ratio_[k]), 4),
                "pos": pole_summary(pos_idx),
                "neg": pole_summary(neg_idx),
                "vector": [round(float(x), 5) for x in vec],
            }
        )

    # Semantic concept steering vectors via L2-regularized LogisticRegression in 256-D
    concept_axes: list[dict[str, Any]] = []
    for cid, cname, keywords in CONCEPT_DEFINITIONS:
        y = np.array(
            [1 if (set(song_tags_list[i]) & keywords) else 0 for i in range(num_songs)],
            dtype=np.int32,
        )
        pos_count = int(y.sum())
        if pos_count < 15 or pos_count > num_songs - 15:
            continue
        clf = LogisticRegression(max_iter=300, class_weight="balanced", random_state=cfg.seed)
        clf.fit(song_vecs, y)
        probs = clf.predict_proba(song_vecs)[:, 1]
        auc = float(roc_auc_score(y, probs))
        if auc < 0.72:
            continue
        w_vec = clf.coef_[0].astype(np.float32)
        w_vec /= np.linalg.norm(w_vec) + 1e-8
        top_examples = np.argsort(-(song_vecs @ w_vec))[:4]
        concept_axes.append(
            {
                "id": cid,
                "name": cname,
                "auc": round(auc, 3),
                "count": pos_count,
                "examples": [
                    f"{songs_raw[int(i)]['title']} — {songs_raw[int(i)]['artist']}"
                    for i in top_examples
                ],
                "vector": [round(float(x), 5) for x in w_vec],
            }
        )

    # K-Means clusters for visual constellation coloring & cluster teleporting
    n_clusters = min(14, max(6, num_songs // 150))
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=cfg.seed, n_init=5, batch_size=512)
    cluster_ids = kmeans.fit_predict(song_vecs)
    palette = [
        "#38bdf8", "#f472b6", "#a78bfa", "#34d399", "#fbbf24",
        "#fb7185", "#2dd4bf", "#818cf8", "#f97316", "#22d3ee",
        "#c084fc", "#4ade80", "#facc15", "#e879f9",
    ]
    clusters: list[dict[str, Any]] = []
    for c in range(n_clusters):
        members = np.where(cluster_ids == c)[0]
        centroid = song_vecs[members].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8
        tc: Counter[str] = Counter()
        ac: Counter[str] = Counter()
        for idx in members:
            for t in song_tags_list[int(idx)]:
                tc[t] += 1
            ac[songs_raw[int(idx)]["artist"]] += 1
        top_t = [_pretty_tag(t) for t, _ in tc.most_common(3)]
        top_a = [a for a, _ in ac.most_common(3)]
        cname = " / ".join(top_t[:2]) if top_t else (top_a[0] if top_a else f"Region {c + 1}")
        clusters.append(
            {
                "id": c,
                "name": cname,
                "color": palette[c % len(palette)],
                "count": int(len(members)),
                "topTags": top_t,
                "topArtists": top_a,
                "centroid": [round(float(x), 5) for x in centroid],
            }
        )

    # Archetypal listeners from the real multi-user cohort
    archetypes: list[dict[str, Any]] = []
    if len(all_user_vecs) >= 12:
        U_mat = np.stack(all_user_vecs, axis=0)
        n_arch = min(12, len(U_mat))
        u_km = MiniBatchKMeans(n_clusters=n_arch, random_state=cfg.seed, n_init=5)
        u_labels = u_km.fit_predict(U_mat)
        for a_idx in range(n_arch):
            u_members = np.where(u_labels == a_idx)[0]
            if len(u_members) == 0:
                continue
            center = U_mat[u_members].mean(axis=0)
            center /= np.linalg.norm(center) + 1e-8
            nearest_songs = np.argsort(-(song_vecs @ center))[:15]
            tc: Counter[str] = Counter()
            ac: Counter[str] = Counter()
            for sid in nearest_songs:
                for t in song_tags_list[int(sid)]:
                    tc[t] += 1
                ac[songs_raw[int(sid)]["artist"]] += 1
            top_t = [_pretty_tag(t) for t, _ in tc.most_common(2)]
            top_a = [a for a, _ in ac.most_common(3)]
            label = " & ".join(top_t) if top_t else (top_a[0] if top_a else f"Listener {a_idx + 1}")
            archetypes.append(
                {
                    "id": f"arch_{a_idx}",
                    "name": f"{label} Listener",
                    "cohortSize": int(len(u_members)),
                    "topArtists": top_a,
                    "vector": [round(float(x), 5) for x in center],
                }
            )

    # 2D Constellation Layout (PCA-initialized cosine t-SNE)
    print("Computing 2D constellation projection (cosine t-SNE)...")
    tsne_perp = min(35, max(10, (num_songs - 1) // 4))
    tsne = TSNE(
        n_components=2,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        perplexity=tsne_perp,
        max_iter=750,
        random_state=cfg.seed,
    )
    coords_2d = tsne.fit_transform(song_vecs).astype(np.float32)
    coords_2d -= coords_2d.mean(axis=0, keepdims=True)
    scale = float(np.percentile(np.abs(coords_2d), 99) + 1e-6)
    coords_2d = np.clip(coords_2d / scale, -1.05, 1.05)

    # Save artifacts
    np.save(cfg.artifacts_dir / "song_embeddings.npy", song_vecs)
    np.save(cfg.artifacts_dir / "coords_2d.npy", coords_2d)
    torch.save(model.state_dict(), cfg.artifacts_dir / "model.pt")

    enriched_songs: list[dict[str, Any]] = []
    for i, s in enumerate(songs_raw):
        enriched_songs.append(
            {
                "id": i,
                "videoId": s["videoId"],
                "title": s["title"],
                "artist": s["artist"],
                "album": s.get("album", ""),
                "durationSec": int(s.get("durationSec") or 0),
                "year": s.get("year"),
                "thumb": s.get("thumb", ""),
                "tags": [_pretty_tag(t) for t in song_tags_list[i][:6]],
                "cluster": int(cluster_ids[i]),
                "x": round(float(coords_2d[i, 0]), 4),
                "y": round(float(coords_2d[i, 1]), 4),
                "inLibrary": i in library_set,
                "isLiked": i in liked_set,
            }
        )

    imported_playlists = []
    for pl in user_lib.get("playlists", []):
        sids = [vid_to_idx[v] for v in pl.get("videoIds", []) if v in vid_to_idx]
        sids = list(dict.fromkeys(sids))
        if sids:
            imported_playlists.append(
                {
                    "id": f"ytm_{pl['id']}",
                    "name": pl["name"],
                    "description": pl.get("description", ""),
                    "songIds": sids,
                    "source": "ytm",
                }
            )

    eval_report = {
        "dim": cfg.dim,
        "epochs": cfg.epochs,
        "device": str(device),
        "dataset": {
            "numSongs": num_songs,
            "numArtists": len(artist_vocab),
            "numTrainingUsers": len(users_train),
            "numLastfmUsersMatched": lfm_matched_users,
            "numCommunityCurators": sum(1 for u in users_train if u["source"] == "ytm_pl"),
            "numCoOccurrencePairs": len(co_pairs),
            "nickLikedCount": len(liked_set),
            "nickLibraryTotal": len(library_set),
            "nickValHeldOut": len(nick_val_ids),
        },
        "geometry": {
            "effectiveRank": round(eff_rank, 2),
            "meanPairwiseCosine": round(mean_pairwise_cos, 4),
            "int8QuantCosineError": round(quant_cos_err, 6),
        },
        "evalNickHeldOut": {
            "random": {k: round(v, 4) for k, v in baseline_random_nick.items()},
            "contentSvd": {k: round(v, 4) for k, v in baseline_content_nick.items()},
            "twoTower256d": {k: round(v, 4) for k, v in trained_nick_metrics.items()},
        },
        "evalMultiUserCohort": {
            "contentSvd": {k: round(v, 4) for k, v in baseline_content_cohort.items()},
            "twoTower256d": {k: round(v, 4) for k, v in trained_cohort_metrics.items()},
        },
    }

    space_data = {
        "dim": cfg.dim,
        "homeVector": [round(float(x), 5) for x in home_vector],
        "pcaAxes": pca_axes,
        "conceptAxes": concept_axes,
        "clusters": clusters,
        "archetypes": archetypes,
        "importedPlaylists": imported_playlists,
        "metrics": eval_report,
    }

    (cfg.artifacts_dir / "songs_enriched.json").write_text(
        json.dumps(enriched_songs), encoding="utf-8"
    )
    (cfg.artifacts_dir / "space.json").write_text(json.dumps(space_data), encoding="utf-8")
    (cfg.artifacts_dir / "eval_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )
    return eval_report
