"""v3 Full-Scale Multimodal Embedder: Dual Audio (CLAP+AST) + 7-Day ListenBrainz + 4096 Hard-Neg InfoNCE + 2-Layer LightGCN + Controlled Ablations."""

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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score

from latent_tuner.audio_embed import SONIC_PROMPTS
from latent_tuner.listenbrainz import normalize_track_title
from latent_tuner.public_data import normalize_artist_name
from latent_tuner.train import (
    CONCEPT_DEFINITIONS,
    _compute_effective_rank,
    _eval_ranking,
    _pretty_tag,
)
from latent_tuner.train_v2 import (
    ResBlock,
    _compute_text_embeddings,
    _pad_histories,
    _uniformity_loss,
)


@dataclass
class TrainV3Config:
    raw_dir: Path = Path("data/raw")
    public_dir: Path = Path("data/public")
    artifacts_dir: Path = Path("artifacts")
    ablation_epochs: int = 28
    final_epochs: int = 75
    dim: int = 256
    hidden_dim: int = 768
    batch_size: int = 512
    neg_pool_size: int = 3584  # + 512 batch = 4,096 negatives per step!
    lr: float = 1.8e-3
    weight_decay: float = 2e-4
    max_export_songs: int = 26_000
    seed: int = 42


def build_normalized_song_graph(
    num_songs: int,
    co_pairs: list[tuple[int, int]],
    users_train: list[dict[str, Any]],
    max_neighbors_per_song: int = 24,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build sparse symmetric normalized song-song adjacency D^(-1/2) A D^(-1/2) from TRAINING interactions only."""
    edge_weights: dict[tuple[int, int], float] = defaultdict(float)

    # 1) Radio & community playlist session pairs (strong direct song-song signal)
    for a, b in co_pairs:
        if a == b:
            continue
        u, v = (a, b) if a < b else (b, a)
        edge_weights[(u, v)] += 1.5

    # 2) Sampled co-listening edges from multi-user training profiles (strictly training items only!)
    rng = random.Random(1337)
    for u_rec in users_train:
        if u_rec["source"] == "nick":
            continue
        items = [s for s, _ in u_rec["items"]]
        if len(items) < 2:
            continue
        sample = items if len(items) <= 16 else rng.sample(items, 16)
        w = 0.35 / math.sqrt(len(sample))
        for i in range(len(sample)):
            a = sample[i]
            for j in range(i + 1, min(i + 5, len(sample))):
                b = sample[j]
                if a != b:
                    lo, hi = (a, b) if a < b else (b, a)
                    edge_weights[(lo, hi)] += w

    # Keep top-K strongest neighbors per node so graph stays sparse and clean
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (u, v), w in edge_weights.items():
        adj[u].append((v, w))
        adj[v].append((u, w))

    pruned: dict[tuple[int, int], float] = {}
    for u, nbrs in adj.items():
        nbrs.sort(key=lambda x: -x[1])
        for v, w in nbrs[:max_neighbors_per_song]:
            lo, hi = (u, v) if u < v else (v, u)
            pruned[(lo, hi)] = max(pruned.get((lo, hi), 0.0), math.log1p(w))

    # Symmetric degree normalization
    deg = np.zeros(num_songs, dtype=np.float32)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (u, v), w in pruned.items():
        deg[u] += w
        deg[v] += w

    for (u, v), w in pruned.items():
        norm_w = w / math.sqrt(max(deg[u] * deg[v], 1e-8))
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([norm_w, norm_w])

    # Self-loop fallback for isolated nodes so sparse mm never zeroes them out
    for i in range(num_songs):
        if deg[i] <= 1e-8:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)

    indices = torch.tensor([rows, cols], dtype=torch.long, device=device)
    values = torch.tensor(vals, dtype=torch.float32, device=device)
    mat = torch.sparse_coo_tensor(indices, values, size=(num_songs, num_songs), device=device).coalesce()
    print(
        f"Built normalized song graph: {num_songs:,} nodes, {len(pruned):,} undirected edges "
        f"(avg degree {2 * len(pruned) / max(num_songs, 1):.1f}).",
        flush=True,
    )
    return mat


class V3GraphMultimodalEmbedder(nn.Module):
    """Dual-audio (CLAP+AST) + BGE text + LightGCN 2-layer song graph + 4-head User Tower on S^(dim-1)."""

    def __init__(
        self,
        num_songs: int,
        num_artists: int,
        clap_dim: int,
        ast_dim: int,
        text_dim: int,
        num_tags: int,
        num_sonic: int,
        dim: int = 256,
        hidden_dim: int = 768,
        use_ast: bool = True,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_ast = use_ast
        self.use_graph = use_graph

        self.clap_proj = nn.Sequential(
            nn.Linear(clap_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        if use_ast:
            self.ast_proj = nn.Sequential(
                nn.Linear(ast_dim + 1, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.15),
            )
        else:
            self.ast_proj = None

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.artist_emb = nn.Embedding(num_artists, 256)
        self.artist_proj = nn.Sequential(nn.Linear(256, hidden_dim), nn.LayerNorm(hidden_dim))
        self.song_res = nn.Embedding(num_songs, hidden_dim)
        nn.init.normal_(self.artist_emb.weight, std=0.04)
        nn.init.normal_(self.song_res.weight, std=0.01)

        self.fusion_blocks = nn.Sequential(
            ResBlock(hidden_dim, dropout=0.15),
            ResBlock(hidden_dim, dropout=0.15),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

        # Dual-audio distillation target projector
        aud_target_in = clap_dim + (ast_dim if use_ast else 0)
        self.audio_distill = nn.Sequential(
            nn.Linear(aud_target_in, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # Learnable LightGCN layer mixing logits [self, 1-hop, 2-hop]
        self.graph_alpha = nn.Parameter(torch.tensor([0.8, 0.25, -0.35]))

        # 4-head taste-attention User Tower
        self.user_q = nn.Parameter(torch.randn(4, dim) * 0.05)
        self.user_k = nn.Linear(dim, dim)
        self.user_v = nn.Linear(dim, dim)
        self.user_out = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, dim),
        )

        self.tag_head = nn.Linear(dim, num_tags)
        self.sonic_head = nn.Linear(dim, num_sonic)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.075)))

    def encode_base_songs(
        self,
        song_ids: torch.Tensor,
        artist_ids: torch.Tensor,
        clap_feats: torch.Tensor,
        ast_feats: torch.Tensor,
        audio_conf: torch.Tensor,
        text_feats: torch.Tensor,
        modality_dropout: bool = False,
    ) -> torch.Tensor:
        c_in = clap_feats
        a_in = ast_feats
        flag = audio_conf.unsqueeze(-1).float()
        art = self.artist_proj(self.artist_emb(artist_ids))
        sres = self.song_res(song_ids)

        if modality_dropout and self.training:
            bsz = song_ids.size(0)
            dev = song_ids.device
            art = art * (torch.rand(bsz, 1, device=dev) > 0.35).float()
            sres = sres * (torch.rand(bsz, 1, device=dev) > 0.55).float()
            keep_aud = (torch.rand(bsz, 1, device=dev) > 0.15).float()
            c_in = c_in * keep_aud
            a_in = a_in * keep_aud
            flag = flag * keep_aud

        h = self.clap_proj(torch.cat([c_in, flag], dim=-1)) + self.text_proj(text_feats) + 0.65 * art + 0.25 * sres
        if self.ast_proj is not None:
            h = h + 0.85 * self.ast_proj(torch.cat([a_in, flag], dim=-1))
        return F.normalize(self.fusion_blocks(h), p=2, dim=-1)

    def propagate_graph(self, base_vecs: torch.Tensor, norm_adj: torch.Tensor | None) -> torch.Tensor:
        if not self.use_graph or norm_adj is None:
            return base_vecs
        # Explicitly disable AMP around sparse.mm so CUDA never attempts bfloat16 sparse matmul
        with torch.amp.autocast(device_type=base_vecs.device.type, enabled=False):
            e0 = base_vecs.float()
            e1 = torch.sparse.mm(norm_adj, e0)
            e2 = torch.sparse.mm(norm_adj, e1)
            w = torch.softmax(self.graph_alpha.float(), dim=0)
            out = w[0] * e0 + w[1] * e1 + w[2] * e2
            return F.normalize(out, p=2, dim=-1)

    def encode_user_batch(
        self,
        song_table: torch.Tensor,
        hist_indices: torch.Tensor,
        hist_weights: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        vecs = song_table[hist_indices]
        w_m = hist_weights * hist_mask.float()
        w_n = w_m / w_m.sum(dim=1, keepdim=True).clamp(min=1e-6)
        base_pool = F.normalize(torch.sum(vecs * w_n.unsqueeze(-1), dim=1), p=2, dim=-1)

        keys = F.normalize(self.user_k(vecs), p=2, dim=-1)
        vals = self.user_v(vecs)
        logits = torch.einsum("hd,bld->bhl", F.normalize(self.user_q, p=2, dim=-1), keys) * 4.0
        logits = logits + torch.log(hist_weights.clamp(min=1e-4)).unsqueeze(1)
        logits = logits.masked_fill(~hist_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(logits, dim=-1)
        heads = torch.einsum("bhl,bld->bhd", attn, vals).reshape(vecs.size(0), -1)
        return F.normalize(base_pool + 0.35 * self.user_out(heads), p=2, dim=-1)


def _hard_neg_infonce(
    u_vecs: torch.Tensor,
    pos_vecs: torch.Tensor,
    extra_neg_vecs: torch.Tensor | None,
    logit_scale: torch.Tensor,
    false_neg_mask: torch.Tensor | None = None,
    hard_beta: float = 0.0,
) -> torch.Tensor:
    """User-Song InfoNCE with optional large negative pool & semi-hard negative emphasis."""
    bsz = u_vecs.size(0)
    pos_logits = (u_vecs @ pos_vecs.T) * logit_scale  # [B, B]
    if false_neg_mask is not None:
        pos_logits = pos_logits.masked_fill(false_neg_mask, -1e4)

    targets = torch.arange(bsz, device=u_vecs.device)

    if extra_neg_vecs is None:
        return 0.5 * (F.cross_entropy(pos_logits, targets) + F.cross_entropy(pos_logits.T, targets))

    neg_logits = (u_vecs @ extra_neg_vecs.T) * logit_scale  # [B, M]
    # Hard-negative weighting via log-importance boost on high-scoring negatives
    if hard_beta > 0.0:
        with torch.no_grad():
            hard_w = torch.sigmoid((neg_logits / logit_scale.clamp(min=1.0) - 0.15) * 6.0)
        neg_logits = neg_logits + hard_beta * hard_w * 2.0

    full_logits = torch.cat([pos_logits, neg_logits], dim=1)  # [B, B+M]
    loss_u2s = F.cross_entropy(full_logits, targets)
    loss_s2u = F.cross_entropy(pos_logits.T, targets)
    return 0.65 * loss_u2s + 0.35 * loss_s2u


def train_v3_and_ablations(cfg: TrainV3Config) -> dict[str, Any]:
    """Run controlled 4-way ablation suite on frozen splits, then export the full v3 model."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    user_lib = json.loads((cfg.raw_dir / "user_library.json").read_text(encoding="utf-8"))
    ytm_cat = json.loads((cfg.raw_dir / "ytm_catalog.json").read_text(encoding="utf-8"))
    lfm_path = cfg.public_dir / "lastfm_2k.json"
    lb_7d_path = cfg.public_dir / "listenbrainz_2026_7d.json"
    lb_path = lb_7d_path if lb_7d_path.exists() else (cfg.public_dir / "listenbrainz_2026.json")
    print(f"Using ListenBrainz dataset: {lb_path.name}", flush=True)

    lfm_data = json.loads(lfm_path.read_text(encoding="utf-8")) if lfm_path.exists() else {}
    lb_data = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.exists() else {}

    songs_raw: list[dict[str, Any]] = ytm_cat["songs"]
    num_songs = len(songs_raw)
    vid_to_idx: dict[str, int] = {s["videoId"]: i for i, s in enumerate(songs_raw)}
    artist_tags_map: dict[str, list[str]] = lfm_data.get("artistTags", {})

    artist_vocab: dict[str, int] = {}
    song_artist_idx = np.zeros(num_songs, dtype=np.int64)
    song_primary_artist: list[str] = []
    artist_to_songs: dict[str, list[int]] = defaultdict(list)
    track_key_to_song: dict[tuple[str, str], int] = {}

    for i, s in enumerate(songs_raw):
        primary = normalize_artist_name(s["artists"][0] if s.get("artists") else s["artist"]) or "unknown"
        song_primary_artist.append(primary)
        if primary not in artist_vocab:
            artist_vocab[primary] = len(artist_vocab)
        song_artist_idx[i] = artist_vocab[primary]
        tn = normalize_track_title(s["title"])
        for a in s.get("artists") or [s["artist"]]:
            na = normalize_artist_name(a)
            if na:
                artist_to_songs[na].append(i)
                if tn and (na, tn) not in track_key_to_song:
                    track_key_to_song[(na, tn)] = i

    # Load v3 dual audio (CLAP + AST), falling back to v2 CLAP if needed
    aud3_dir = cfg.artifacts_dir / "audio_v3"
    aud2_dir = cfg.artifacts_dir / "audio"
    if (aud3_dir / "clap_embeddings.npy").exists():
        clap_raw = np.load(aud3_dir / "clap_embeddings.npy").astype(np.float32)
        ast_raw = np.load(aud3_dir / "ast_embeddings.npy").astype(np.float32)
        audio_mask = np.load(aud3_dir / "audio_mask.npy").astype(bool)
        sonic_raw = np.load(aud3_dir / "clap_sonic_scores.npy").astype(np.float32)
    elif (aud2_dir / "clap_embeddings.npy").exists():
        clap_raw = np.load(aud2_dir / "clap_embeddings.npy").astype(np.float32)
        ast_raw = np.zeros((num_songs, 768), dtype=np.float32)
        audio_mask = np.load(aud2_dir / "clap_mask.npy").astype(bool)
        sonic_raw = np.load(aud2_dir / "clap_sonic_scores.npy").astype(np.float32)
    else:
        clap_raw = np.zeros((num_songs, 512), dtype=np.float32)
        ast_raw = np.zeros((num_songs, 768), dtype=np.float32)
        audio_mask = np.zeros(num_songs, dtype=bool)
        sonic_raw = np.zeros((num_songs, len(SONIC_PROMPTS)), dtype=np.float32)

    clap_dim = int(clap_raw.shape[1])
    ast_dim = int(ast_raw.shape[1])
    num_sonic = int(sonic_raw.shape[1])

    # Artist-mean sonic imputation for audio-less tracks whose artist has direct audio
    clap_feats = clap_raw.copy()
    ast_feats = ast_raw.copy()
    audio_conf = audio_mask.astype(np.float32)
    art_c_sum: dict[str, np.ndarray] = {}
    art_a_sum: dict[str, np.ndarray] = {}
    art_cnt: Counter[str] = Counter()
    for i in range(num_songs):
        if audio_mask[i]:
            pa = song_primary_artist[i]
            if pa not in art_c_sum:
                art_c_sum[pa] = clap_raw[i].copy()
                art_a_sum[pa] = ast_raw[i].copy()
            else:
                art_c_sum[pa] += clap_raw[i]
                art_a_sum[pa] += ast_raw[i]
            art_cnt[pa] += 1
    imp_cnt = 0
    for i in range(num_songs):
        if not audio_mask[i]:
            pa = song_primary_artist[i]
            if pa in art_c_sum:
                vc = art_c_sum[pa] / art_cnt[pa]
                va = art_a_sum[pa] / art_cnt[pa]
                clap_feats[i] = vc / (np.linalg.norm(vc) + 1e-8)
                ast_feats[i] = va / (np.linalg.norm(va) + 1e-8)
                audio_conf[i] = 0.5
                imp_cnt += 1

    print(
        f"Dual Audio loaded: {int(audio_mask.sum()):,}/{num_songs:,} direct ({100*audio_mask.mean():.1f}%) "
        f"+ {imp_cnt:,} artist-imputed ({100*(audio_mask.sum()+imp_cnt)/num_songs:.1f}% total).",
        flush=True,
    )

    if audio_mask.any():
        s_mean = sonic_raw[audio_mask].mean(axis=0, keepdims=True)
        s_std = sonic_raw[audio_mask].std(axis=0, keepdims=True) + 1e-6
        sonic_targets = np.where(audio_mask[:, None], (sonic_raw - s_mean) / s_std, 0.0).astype(np.float32)
    else:
        sonic_targets = sonic_raw

    # Tags + BGE text embeddings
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
        st = sorted(tset)
        song_tags_list.append(st)
        for t in st:
            tag_counter[t] += 1

    top_tags = [t for t, c in tag_counter.most_common(140) if c >= 10]
    tag_to_col = {t: j for j, t in enumerate(top_tags)}
    tag_matrix = np.zeros((num_songs, max(len(top_tags), 1)), dtype=np.float32)
    for i, tlist in enumerate(song_tags_list):
        for t in tlist:
            if t in tag_to_col:
                tag_matrix[i, tag_to_col[t]] = 1.0

    text_feats = _compute_text_embeddings(
        songs_raw, song_tags_list, device, cfg.artifacts_dir / "text_bge_embeddings.npy"
    )
    text_unit = text_feats / (np.linalg.norm(text_feats, axis=1, keepdims=True) + 1e-8)

    # Personal library & FROZEN zero-leakage splits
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

    rng = random.Random(cfg.seed)
    nick_by_artist: dict[str, list[int]] = defaultdict(list)
    for sid in sorted(nick_weights.keys()):
        nick_by_artist[song_primary_artist[sid]].append(sid)
    nick_artists_list = sorted(nick_by_artist.keys())
    rng.shuffle(nick_artists_list)
    n_val_artists = max(1, int(0.25 * len(nick_artists_list)))
    val_unseen_artists = set(nick_artists_list[:n_val_artists])
    nick_unseen_artist_val_ids = {sid for a in val_unseen_artists for sid in nick_by_artist[a]}
    rem_nick = [sid for sid in sorted(nick_weights.keys()) if sid not in nick_unseen_artist_val_ids]
    rng.shuffle(rem_nick)
    n_val_trk = max(1, int(0.20 * len(rem_nick)))
    nick_track_val_ids = set(rem_nick[:n_val_trk])
    nick_train_items = [(sid, nick_weights[sid]) for sid in rem_nick[n_val_trk:]]
    nick_all_val_ids = nick_unseen_artist_val_ids | nick_track_val_ids

    # Assemble all users (7-day ListenBrainz + 606 YTM curators + Last.fm + Nick)
    users_train: list[dict[str, Any]] = []
    users_val_cohort: list[tuple[list[tuple[int, float]], set[int]]] = []
    song_degree = np.zeros(num_songs, dtype=np.int32)

    if len(nick_train_items) >= 4:
        users_train.append({"id": "nick", "source": "nick", "items": nick_train_items})

    for pl in ytm_cat.get("communityPlaylists", []):
        sids = list(dict.fromkeys(vid_to_idx[v] for v in pl.get("videoIds", []) if v in vid_to_idx))
        if len(sids) < 6:
            continue
        for s in sids:
            song_degree[s] += 2
        rng.shuffle(sids)
        if rng.random() < 0.15 and len(sids) >= 10:
            sp = max(2, int(0.2 * len(sids)))
            tr = [(s, 1.5) for s in sids[sp:]]
            users_train.append({"id": f"ytm_{pl['id']}", "source": "ytm_pl", "items": tr})
            users_val_cohort.append((tr, set(sids[:sp])))
        else:
            users_train.append({"id": f"ytm_{pl['id']}", "source": "ytm_pl", "items": [(s, 1.5) for s in sids]})

    lb_matched_users = 0
    exact_track_hits_total = 0
    for u in lb_data.get("users", []):
        item_w: dict[int, float] = {}
        for trk in u.get("tracks", []):
            sid = track_key_to_song.get((trk["a"], trk["t"]))
            if sid is not None:
                exact_track_hits_total += 1
                item_w[sid] = max(item_w.get(sid, 0.0), 3.0 * math.log1p(float(trk["w"])))
        for entry in u.get("artists", []):
            msongs = artist_to_songs.get(entry["artist"])
            if not msongs:
                continue
            w = math.log1p(float(entry["weight"]))
            for sid in msongs[:2]:
                item_w[sid] = max(item_w.get(sid, 0.0), w)
        if len(item_w) < 6:
            continue
        lb_matched_users += 1
        for s in item_w:
            song_degree[s] += 1
        items = list(item_w.items())
        rng.shuffle(items)
        if len(users_val_cohort) < 550 and len(items) >= 12 and rng.random() < 0.03:
            u_by_art: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for sid, w in items:
                u_by_art[song_primary_artist[sid]].append((sid, w))
            arts = list(u_by_art.keys())
            if len(arts) >= 6:
                rng.shuffle(arts)
                n_va = max(2, int(0.2 * len(arts)))
                va_set = set(arts[:n_va])
                vs = {sid for a in va_set for sid, _ in u_by_art[a]}
                tr = [(sid, w) for a in arts[n_va:] for sid, w in u_by_art[a]]
                users_train.append({"id": u["userId"], "source": "listenbrainz", "items": tr})
                users_val_cohort.append((tr, vs))
                continue
        users_train.append({"id": u["userId"], "source": "listenbrainz", "items": items})

    lfm_matched = 0
    for u in lfm_data.get("users", []):
        item_w = {}
        for entry in u.get("artists", []):
            msongs = artist_to_songs.get(entry["artist"])
            if not msongs:
                continue
            w = math.log1p(float(entry["weight"]))
            for sid in msongs[:2]:
                item_w[sid] = max(item_w.get(sid, 0.0), w)
        if len(item_w) < 6:
            continue
        lfm_matched += 1
        users_train.append({"id": u["userId"], "source": "lastfm", "items": list(item_w.items())})

    co_pairs: list[tuple[int, int]] = []
    for sess in ytm_cat.get("sessions", []):
        src = str(sess.get("source", ""))
        is_personal = src.startswith(("playlist:", "radio_user:"))
        sids = [
            vid_to_idx[v]
            for v in sess.get("videoIds", [])
            if v in vid_to_idx and not (is_personal and vid_to_idx[v] in nick_all_val_ids)
        ]
        n = len(sids)
        if n < 2:
            continue
        for s in sids:
            song_degree[s] += 1
        for i in range(n):
            a = sids[i]
            for j in range(i + 1, min(i + 5, n)):
                b = sids[j]
                if a != b:
                    co_pairs.append((a, b))
                    if len(co_pairs) >= 350_000:
                        break
            if len(co_pairs) >= 350_000:
                break
    rng.shuffle(co_pairs)

    print(
        f"v3 Dataset ready: {num_songs:,} songs, {len(users_train):,} training users "
        f"({lb_matched_users:,} ListenBrainz 7d with {exact_track_hits_total:,} exact track hits, "
        f"{sum(1 for u in users_train if u['source'] == 'ytm_pl'):,} YTM curators, {lfm_matched:,} Last.fm), "
        f"{len(co_pairs):,} co-pairs, {len(users_val_cohort)} val cohort users.",
        flush=True,
    )

    # Build sparse normalized song graph STRICTLY from training interactions (zero held-out leakage!)
    norm_adj = build_normalized_song_graph(num_songs, co_pairs, users_train, max_neighbors_per_song=24, device=device)

    # Evaluation helper on identical frozen splits
    nick_train_set = {s for s, _ in nick_train_items}
    nick_seen_artists = {song_primary_artist[s] for s in nick_train_set}
    unseen_artist_mask = {i for i in range(num_songs) if song_primary_artist[i] in nick_seen_artists} | nick_track_val_ids

    def eval_matrix(mat: np.ndarray, user_enc: Any) -> dict[str, dict[str, float]]:
        u_nick = user_enc(nick_train_items, mat)
        m_ua = _eval_ranking(u_nick, mat, unseen_artist_mask, nick_unseen_artist_val_ids)
        m_ut = _eval_ranking(u_nick, mat, nick_train_set | nick_unseen_artist_val_ids, nick_track_val_ids)
        c_list = [
            _eval_ranking(user_enc(tr, mat), mat, {s for s, _ in tr}, vs)
            for tr, vs in users_val_cohort
        ]
        m_c = {
            k: float(np.mean([m[k] for m in c_list])) if c_list else 0.0
            for k in ("recall20", "recall50", "ndcg20", "mrr")
        }
        return {
            "nickUnseenArtist": {k: round(v, 4) for k, v in m_ua.items()},
            "nickUnseenTrack": {k: round(v, 4) for k, v in m_ut.items()},
            "multiUserCohort": {k: round(v, 4) for k, v in m_c.items()},
        }

    def mean_user_enc(items: list[tuple[int, float]], mat: np.ndarray) -> np.ndarray:
        sids = [s for s, _ in items]
        wts = np.array([w for _, w in items], dtype=np.float32)
        v = (mat[sids] * wts[:, None]).sum(axis=0)
        return v / (np.linalg.norm(v) + 1e-8)

    dual_aud_concat = np.concatenate([clap_feats, ast_feats], axis=1)
    dual_aud_unit = dual_aud_concat / (np.linalg.norm(dual_aud_concat, axis=1, keepdims=True) + 1e-8)
    baselines = {
        "textBgeOnly": eval_matrix(text_unit, mean_user_enc),
        "dualAudioOnly": eval_matrix(dual_aud_unit, mean_user_enc),
    }

    # Static GPU tensors shared across all ablation runs
    all_song_ids_t = torch.arange(num_songs, dtype=torch.long, device=device)
    all_artist_ids_t = torch.tensor(song_artist_idx, dtype=torch.long, device=device)
    all_clap_t = torch.tensor(clap_feats, dtype=torch.float32, device=device)
    all_ast_t = torch.tensor(ast_feats, dtype=torch.float32, device=device)
    all_audio_conf_t = torch.tensor(audio_conf, dtype=torch.float32, device=device)
    all_audio_mask_t = torch.tensor(audio_mask, dtype=torch.bool, device=device)
    all_text_t = torch.tensor(text_feats, dtype=torch.float32, device=device)
    all_tags_t = torch.tensor(tag_matrix, dtype=torch.float32, device=device)
    all_sonic_t = torch.tensor(sonic_targets, dtype=torch.float32, device=device)

    nick_user = next((u for u in users_train if u["source"] == "nick"), None)
    cohort_users = [u for u in users_train if u["source"] != "nick"]
    for u in users_train:
        u["item_set"] = {s for s, _ in u["items"]}

    def run_variant(
        name: str,
        epochs: int,
        use_ast: bool,
        use_hard_neg: bool,
        use_graph: bool,
    ) -> tuple[dict[str, dict[str, float]], V3GraphMultimodalEmbedder, np.ndarray]:
        print(
            f"\n=== Training Variant [{name}] (epochs={epochs}, ast={use_ast}, hard_neg={use_hard_neg}, graph={use_graph}) ===",
            flush=True,
        )
        torch.manual_seed(cfg.seed)
        local_rng = random.Random(cfg.seed)
        model = V3GraphMultimodalEmbedder(
            num_songs=num_songs,
            num_artists=len(artist_vocab),
            clap_dim=clap_dim,
            ast_dim=ast_dim,
            text_dim=text_feats.shape[1],
            num_tags=tag_matrix.shape[1],
            num_sonic=num_sonic,
            dim=cfg.dim,
            hidden_dim=cfg.hidden_dim,
            use_ast=use_ast,
            use_graph=use_graph,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
        use_amp = device.type == "cuda"
        steps_per_epoch = 100
        pair_cursor = 0
        # Full-catalog encoding every step when use_graph=True (fast on A10G CUDA: ~18ms/step in bfloat16!)
        for epoch in range(1, epochs + 1):
            model.train()
            tot_loss = tot_us = tot_ss = 0.0
            for _ in range(steps_per_epoch):
                opt.zero_grad(set_to_none=True)
                inc_nick = nick_user is not None and local_rng.random() < 0.40
                n_c = min(cfg.batch_size - (1 if inc_nick else 0), len(cohort_users))
                u_batch = local_rng.sample(cohort_users, k=n_c)
                if inc_nick and nick_user is not None:
                    u_batch.append(nick_user)

                histories: list[tuple[list[int], list[float]]] = []
                pos_songs: list[int] = []
                for u in u_batch:
                    items = u["items"]
                    pi = local_rng.randrange(len(items))
                    psid = items[pi][0]
                    ctx = [items[j] for j in range(len(items)) if j != pi]
                    if len(ctx) > 4:
                        keep = max(3, int(len(ctx) * local_rng.uniform(0.55, 0.90)))
                        ctx = local_rng.sample(ctx, k=min(keep, 64))
                    histories.append(([s for s, _ in ctx], [w for _, w in ctx]))
                    pos_songs.append(psid)

                bsz_u = len(u_batch)
                fn_np = np.zeros((bsz_u, bsz_u), dtype=bool)
                for i, u in enumerate(u_batch):
                    iset = u["item_set"]
                    for j, psid in enumerate(pos_songs):
                        if i != j and psid in iset:
                            fn_np[i, j] = True
                fn_mask = torch.tensor(fn_np, dtype=torch.bool, device=device)

                h_idx, h_wts, h_mask = _pad_histories(histories, max_len=64, device=device)
                pos_t = torch.tensor(pos_songs, dtype=torch.long, device=device)

                if pair_cursor + cfg.batch_size > len(co_pairs):
                    local_rng.shuffle(co_pairs)
                    pair_cursor = 0
                bp = co_pairs[pair_cursor : pair_cursor + cfg.batch_size]
                pair_cursor += cfg.batch_size
                a_t = torch.tensor([p[0] for p in bp], dtype=torch.long, device=device)
                b_t = torch.tensor([p[1] for p in bp], dtype=torch.long, device=device)

                aux_idx = torch.randint(0, num_songs, (512,), device=device)
                uni_idx = torch.randint(0, num_songs, (256,), device=device)
                neg_idx = (
                    torch.randint(0, num_songs, (cfg.neg_pool_size,), device=device)
                    if use_hard_neg
                    else None
                )

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logit_scale = model.log_temp.exp().clamp(max=35.0)
                    if use_graph:
                        # End-to-end 2-layer LightGCN over full 44k song graph on GPU
                        base_all = model.encode_base_songs(
                            all_song_ids_t,
                            all_artist_ids_t,
                            all_clap_t,
                            all_ast_t,
                            all_audio_conf_t,
                            all_text_t,
                            modality_dropout=True,
                        )
                        all_vecs = model.propagate_graph(base_all, norm_adj)
                        u_vecs = model.encode_user_batch(all_vecs, h_idx, h_wts, h_mask)
                        pos_vecs = all_vecs[pos_t]
                        extra_negs = all_vecs[neg_idx] if neg_idx is not None else None
                        a_vecs, b_vecs = all_vecs[a_t], all_vecs[b_t]
                        aux_vecs, uni_vecs = all_vecs[aux_idx], all_vecs[uni_idx]
                    else:
                        parts = [h_idx.reshape(-1), pos_t, a_t, b_t, aux_idx, uni_idx]
                        if neg_idx is not None:
                            parts.append(neg_idx)
                        flat = torch.cat(parts)
                        uniq, inv = torch.unique(flat, return_inverse=True)
                        sub = model.encode_base_songs(
                            uniq,
                            all_artist_ids_t[uniq],
                            all_clap_t[uniq],
                            all_ast_t[uniq],
                            all_audio_conf_t[uniq],
                            all_text_t[uniq],
                            modality_dropout=True,
                        )
                        o0 = h_idx.numel()
                        o1 = o0 + pos_t.numel()
                        o2 = o1 + a_t.numel()
                        o3 = o2 + b_t.numel()
                        o4 = o3 + aux_idx.numel()
                        o5 = o4 + uni_idx.numel()
                        u_vecs = model.encode_user_batch(sub, inv[:o0].reshape(h_idx.shape), h_wts, h_mask)
                        pos_vecs = sub[inv[o0:o1]]
                        a_vecs, b_vecs = sub[inv[o1:o2]], sub[inv[o2:o3]]
                        aux_vecs, uni_vecs = sub[inv[o3:o4]], sub[inv[o4:o5]]
                        extra_negs = sub[inv[o5:]] if neg_idx is not None else None

                    loss_us = _hard_neg_infonce(
                        u_vecs,
                        pos_vecs,
                        extra_negs,
                        logit_scale,
                        false_neg_mask=fn_mask,
                        hard_beta=0.30 if use_hard_neg else 0.0,
                    )
                    loss_ss = _hard_neg_infonce(a_vecs, b_vecs, None, logit_scale)
                    loss_tag = F.binary_cross_entropy_with_logits(
                        model.tag_head(aux_vecs), all_tags_t[aux_idx]
                    )

                    aux_has_aud = all_audio_mask_t[aux_idx]
                    if aux_has_aud.any():
                        av = aux_vecs[aux_has_aud]
                        aud_in = (
                            torch.cat([all_clap_t[aux_idx][aux_has_aud], all_ast_t[aux_idx][aux_has_aud]], dim=-1)
                            if use_ast
                            else all_clap_t[aux_idx][aux_has_aud]
                        )
                        aud_tgt = F.normalize(model.audio_distill(aud_in), p=2, dim=-1)
                        loss_aud = (1.0 - (av * aud_tgt).sum(dim=-1)).mean()
                        loss_sonic = F.mse_loss(model.sonic_head(av), all_sonic_t[aux_idx][aux_has_aud])
                    else:
                        loss_aud = torch.tensor(0.0, device=device)
                        loss_sonic = torch.tensor(0.0, device=device)

                    loss_uni = _uniformity_loss(uni_vecs.float())
                    loss = (
                        loss_us
                        + 0.65 * loss_ss
                        + 0.40 * loss_tag
                        + 0.35 * loss_aud
                        + 0.30 * loss_sonic
                        + 0.07 * loss_uni
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item())
                tot_us += float(loss_us.item())
                tot_ss += float(loss_ss.item())

            sched.step()
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(
                    f"  [{name}] Epoch {epoch:02d}/{epochs} | loss={tot_loss/steps_per_epoch:.4f} "
                    f"us={tot_us/steps_per_epoch:.4f} ss={tot_ss/steps_per_epoch:.4f}",
                    flush=True,
                )

        # Full eval extraction
        model.eval()
        with torch.no_grad():
            chunks: list[torch.Tensor] = []
            for st in range(0, num_songs, 4096):
                en = min(st + 4096, num_songs)
                chunks.append(
                    model.encode_base_songs(
                        all_song_ids_t[st:en],
                        all_artist_ids_t[st:en],
                        all_clap_t[st:en],
                        all_ast_t[st:en],
                        all_audio_conf_t[st:en],
                        all_text_t[st:en],
                        modality_dropout=False,
                    )
                )
            base_full = torch.cat(chunks, dim=0)
            vecs_t = model.propagate_graph(base_full, norm_adj).float()
            vecs_np = vecs_t.cpu().numpy().astype(np.float32)

        def enc_u(items: list[tuple[int, float]], _m: np.ndarray | None = None) -> np.ndarray:
            ordered = sorted(items, key=lambda x: -x[1])
            hi, hw, hm = _pad_histories(
                [([s for s, _ in ordered], [w for _, w in ordered])],
                max_len=len(ordered),
                device=device,
            )
            with torch.no_grad():
                return model.encode_user_batch(vecs_t, hi, hw, hm)[0].float().cpu().numpy().astype(np.float32)

        metrics = eval_matrix(vecs_np, enc_u)
        print(f"  => [{name}] Eval: {json.dumps(metrics)}", flush=True)
        return metrics, model, vecs_np

    # Controlled 4-Way Ablation Suite on identical frozen splits!
    ablations: dict[str, dict[str, dict[str, float]]] = dict(baselines)
    m_a, _, _ = run_variant("A_v2_baseline", cfg.ablation_epochs, use_ast=False, use_hard_neg=False, use_graph=False)
    ablations["A_v2_baseline"] = m_a
    m_b, _, _ = run_variant("B_dual_audio_AST", cfg.ablation_epochs, use_ast=True, use_hard_neg=False, use_graph=False)
    ablations["B_dual_audio_AST"] = m_b
    m_c, _, _ = run_variant("C_hard_neg_4096", cfg.ablation_epochs, use_ast=True, use_hard_neg=True, use_graph=False)
    ablations["C_hard_neg_4096"] = m_c
    m_d, model_d, vecs_d = run_variant("D_full_v3_LightGCN", cfg.final_epochs, use_ast=True, use_hard_neg=True, use_graph=True)
    ablations["D_full_v3_LightGCN"] = m_d

    # Pick winner between C (retrained to final_epochs if C beat D on cohort) and D
    if m_c["multiUserCohort"]["ndcg20"] > m_d["multiUserCohort"]["ndcg20"] + 0.015:
        print("Variant C outperformed LightGCN on cohort; training C for full final epochs...", flush=True)
        m_win, best_model, song_vecs_full = run_variant(
            "C_full_hard_neg_4096", cfg.final_epochs, use_ast=True, use_hard_neg=True, use_graph=False
        )
        winner_name = "C_full_hard_neg_4096"
        ablations[winner_name] = m_win
    else:
        winner_name = "D_full_v3_LightGCN"
        best_model = model_d
        song_vecs_full = vecs_d
        m_win = m_d

    (cfg.artifacts_dir / "ablation_report.json").write_text(
        json.dumps({"winner": winner_name, "ablations": ablations}, indent=2), encoding="utf-8"
    )

    song_vecs_t_full = torch.tensor(song_vecs_full, dtype=torch.float32, device=device)

    def encode_user_final(items: list[tuple[int, float]]) -> np.ndarray:
        if not items:
            v = song_vecs_full.mean(axis=0)
            return v / (np.linalg.norm(v) + 1e-8)
        ordered = sorted(items, key=lambda x: -x[1])
        hi, hw, hm = _pad_histories(
            [([s for s, _ in ordered], [w for _, w in ordered])],
            max_len=len(ordered),
            device=device,
        )
        with torch.no_grad():
            return best_model.encode_user_batch(song_vecs_t_full, hi, hw, hm)[0].float().cpu().numpy().astype(np.float32)

    home_vector = encode_user_final([(sid, nick_weights[sid]) for sid in sorted(nick_weights.keys())])

    # Export top curated 26,000 tracks (ALL personal + direct audio + highest-connected)
    if num_songs > cfg.max_export_songs:
        prio = (
            (np.array([1 if i in library_set else 0 for i in range(num_songs)]) * 1_000_000)
            + (audio_mask.astype(np.int32) * 8_000)
            + song_degree * 10
        )
        keep_indices = np.sort(np.argsort(-prio)[: cfg.max_export_songs])
    else:
        keep_indices = np.arange(num_songs)

    old_to_new = {int(old): new for new, old in enumerate(keep_indices)}
    song_vecs = song_vecs_full[keep_indices]
    songs_exp = [songs_raw[int(i)] for i in keep_indices]
    tags_exp = [song_tags_list[int(i)] for i in keep_indices]
    audio_mask_exp = audio_mask[keep_indices]
    sonic_exp = sonic_targets[keep_indices]
    n_exp = len(songs_exp)
    lib_exp = {old_to_new[i] for i in library_set if i in old_to_new}
    liked_exp = {old_to_new[i] for i in liked_set if i in old_to_new}

    # Geometry metrics
    max_abs = np.max(np.abs(song_vecs), axis=1, keepdims=True) + 1e-8
    q_i8 = np.clip(np.round((song_vecs / max_abs) * 127.0), -127, 127).astype(np.int8)
    deq = q_i8.astype(np.float32) * (max_abs / 127.0)
    deq /= np.linalg.norm(deq, axis=1, keepdims=True) + 1e-8
    quant_err = float(np.mean(1.0 - np.sum(song_vecs * deq, axis=1)))
    s_idx = np.random.default_rng(cfg.seed).choice(n_exp, size=min(1500, n_exp), replace=False)
    s_sim = song_vecs[s_idx] @ song_vecs[s_idx].T
    mean_pw_cos = float((s_sim.sum() - len(s_idx)) / (len(s_idx) * (len(s_idx) - 1)))
    eff_rank = _compute_effective_rank(song_vecs)

    # Personal Taste Facets (Sub-Homes)
    taste_facets: list[dict[str, Any]] = []
    lib_list = sorted(lib_exp)
    if len(lib_list) >= 25:
        n_f = min(5, max(3, len(lib_list) // 80))
        km_f = MiniBatchKMeans(n_clusters=n_f, random_state=cfg.seed, n_init=8)
        fl = km_f.fit_predict(song_vecs[lib_list])
        for fid in range(n_f):
            fm = [lib_list[j] for j in range(len(lib_list)) if fl[j] == fid]
            if len(fm) < 5:
                continue
            fc = song_vecs[fm].mean(axis=0)
            fc /= np.linalg.norm(fc) + 1e-8
            ac: Counter[str] = Counter()
            tc: Counter[str] = Counter()
            for idx in fm:
                ac[songs_exp[idx]["artist"]] += 1
                for t in tags_exp[idx]:
                    tc[t] += 1
            top_a = [a for a, _ in ac.most_common(4)]
            top_t = [_pretty_tag(t) for t, _ in tc.most_common(2)]
            taste_facets.append(
                {
                    "id": f"facet_{fid}",
                    "name": " / ".join(top_t) if top_t else f"{top_a[0]} Vibe",
                    "count": len(fm),
                    "topArtists": top_a,
                    "vector": [round(float(x), 5) for x in fc],
                }
            )
        taste_facets.sort(key=lambda x: -x["count"])

    # PCA Axes
    pca = PCA(n_components=min(20, cfg.dim, n_exp - 1), random_state=cfg.seed)
    proj_pca = pca.fit_transform(song_vecs)
    pca_axes: list[dict[str, Any]] = []
    for k in range(pca.n_components_):
        vec = pca.components_[k].astype(np.float32)
        vec /= np.linalg.norm(vec) + 1e-8
        sc = proj_pca[:, k]

        def pole_summary(indices: np.ndarray) -> dict[str, Any]:
            tc: Counter[str] = Counter()
            ac: Counter[str] = Counter()
            for idx in indices:
                for t in tags_exp[int(idx)]:
                    tc[t] += 1
                ac[songs_exp[int(idx)]["artist"]] += 1
            tags = [_pretty_tag(t) for t, _ in tc.most_common(3)]
            artists = [a for a, _ in ac.most_common(3)]
            return {"label": " · ".join(tags[:2]) if tags else (artists[0] if artists else "Pole"), "tags": tags, "artists": artists}

        pca_axes.append(
            {
                "id": f"pc{k + 1}",
                "name": f"PC {k + 1}",
                "variance": round(float(pca.explained_variance_ratio_[k]), 4),
                "pos": pole_summary(np.argsort(-sc)[:50]),
                "neg": pole_summary(np.argsort(sc)[:50]),
                "vector": [round(float(x), 5) for x in vec],
            }
        )

    def _slerp_np(u0: np.ndarray, u1: np.ndarray, t: float) -> np.ndarray:
        c = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
        om = math.acos(c)
        v = (1 - t) * u0 + t * u1 if om < 1e-4 else (math.sin((1 - t) * om) * u0 + math.sin(t * om) * u1) / math.sin(om)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

    # Calibrated Genre & Real-Audio Sonic Concept Axes
    concept_axes: list[dict[str, Any]] = []
    steering_bench: dict[str, dict[str, float]] = {}

    for cid, cname, keywords in CONCEPT_DEFINITIONS:
        y = np.array([1 if (set(tags_exp[i]) & keywords) else 0 for i in range(n_exp)], dtype=np.int32)
        pos_count = int(y.sum())
        if pos_count < 25 or pos_count > n_exp - 25:
            continue
        clf = LogisticRegression(max_iter=300, class_weight="balanced", random_state=cfg.seed)
        clf.fit(song_vecs, y)
        probs = clf.predict_proba(song_vecs)[:, 1]
        auc = float(roc_auc_score(y, probs))
        if auc < 0.75:
            continue
        w_vec = clf.coef_[0].astype(np.float32)
        w_vec /= np.linalg.norm(w_vec) + 1e-8
        pos_ids = np.where(y == 1)[0]
        top_pos = pos_ids[np.argsort(-probs[pos_ids])[:200]]
        cent = song_vecs[top_pos].mean(axis=0)
        cent /= np.linalg.norm(cent) + 1e-8
        top_ex = np.argsort(-(song_vecs @ cent))[:4]
        concept_axes.append(
            {
                "id": cid,
                "name": cname,
                "kind": "genre",
                "auc": round(auc, 3),
                "count": pos_count,
                "examples": [f"{songs_exp[int(i)]['title']} — {songs_exp[int(i)]['artist']}" for i in top_ex],
                "vector": [round(float(x), 5) for x in w_vec],
                "centroid": [round(float(x), 5) for x in cent],
            }
        )
        if cid in ("jazz_soul", "classical", "ambient", "breakcore", "folk", "metal", "hiphop", "shoegaze"):
            pur45 = float(y[np.argsort(-(song_vecs @ _slerp_np(home_vector, cent, 0.45)))[:10]].mean())
            pur70 = float(y[np.argsort(-(song_vecs @ _slerp_np(home_vector, cent, 0.70)))[:10]].mean())
            steering_bench[cid] = {"purity10_at_45pct": round(pur45, 2), "purity10_at_70pct": round(pur70, 2)}

    # Calibrated CLAP Audio Sonic Axes (top-90th percentile exemplars trained via LogisticRegression in S^255!)
    audio_steering_bench: dict[str, dict[str, float]] = {}
    sonic_axis_ids = {
        "sonic_energetic", "sonic_chill", "sonic_aggressive", "sonic_acoustic",
        "sonic_dreamy", "sonic_melancholic", "sonic_instrumental", "sonic_bright",
    }
    if audio_mask_exp.sum() >= 500:
        emb_idx = np.where(audio_mask_exp)[0]
        for j, (sid_name, s_label, _prompt) in enumerate(SONIC_PROMPTS):
            if sid_name not in sonic_axis_ids:
                continue
            vals = sonic_exp[emb_idx, j]
            hi_thr = float(np.percentile(vals, 88))
            lo_thr = float(np.percentile(vals, 30))
            pos_m = emb_idx[vals >= hi_thr]
            neg_m = emb_idx[vals <= lo_thr]
            if len(pos_m) < 80 or len(neg_m) < 80:
                continue
            X_bin = np.concatenate([song_vecs[pos_m], song_vecs[neg_m]], axis=0)
            y_bin = np.concatenate([np.ones(len(pos_m), dtype=np.int32), np.zeros(len(neg_m), dtype=np.int32)])
            clf = LogisticRegression(max_iter=300, class_weight="balanced", random_state=cfg.seed)
            clf.fit(X_bin, y_bin)
            probs_all = clf.predict_proba(song_vecs)[:, 1]
            auc = float(roc_auc_score(y_bin, clf.predict_proba(X_bin)[:, 1]))
            w_vec = clf.coef_[0].astype(np.float32)
            w_vec /= np.linalg.norm(w_vec) + 1e-8
            # Manifold centroid of top-200 highest-probability AUDIO-VERIFIED tracks!
            top_pos = pos_m[np.argsort(-probs_all[pos_m])[:200]]
            cent_pos = song_vecs[top_pos].mean(axis=0)
            cent_pos /= np.linalg.norm(cent_pos) + 1e-8
            top_ex = np.argsort(-(song_vecs @ cent_pos))[:4]
            concept_axes.append(
                {
                    "id": sid_name,
                    "name": f"Audio: {s_label}",
                    "kind": "audio",
                    "auc": round(auc, 3),
                    "count": int(len(pos_m)),
                    "examples": [f"{songs_exp[int(i)]['title']} — {songs_exp[int(i)]['artist']}" for i in top_ex],
                    "vector": [round(float(x), 5) for x in w_vec],
                    "centroid": [round(float(x), 5) for x in cent_pos],
                }
            )
            # Measure mean z-score shift on audio-embedded top-10 at 55% geodesic blend
            shifted55 = _slerp_np(home_vector, cent_pos, 0.55)
            top10_aud = emb_idx[np.argsort(-(song_vecs[emb_idx] @ shifted55))[:10]]
            home10_aud = emb_idx[np.argsort(-(song_vecs[emb_idx] @ home_vector))[:10]]
            audio_steering_bench[sid_name] = {
                "homeMeanZ": round(float(sonic_exp[home10_aud, j].mean()), 2),
                "steered55MeanZ": round(float(sonic_exp[top10_aud, j].mean()), 2),
                "auc": round(auc, 3),
            }

    # Clusters (16)
    n_clusters = 16
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=cfg.seed, n_init=8, batch_size=1024)
    cluster_ids = kmeans.fit_predict(song_vecs)
    palette = [
        "#38bdf8", "#f472b6", "#a78bfa", "#34d399", "#fbbf24",
        "#fb7185", "#2dd4bf", "#818cf8", "#f97316", "#22d3ee",
        "#c084fc", "#4ade80", "#facc15", "#e879f9", "#60a5fa", "#f43f5e",
    ]
    clusters: list[dict[str, Any]] = []
    for c in range(n_clusters):
        members = np.where(cluster_ids == c)[0]
        cent = song_vecs[members].mean(axis=0)
        cent /= np.linalg.norm(cent) + 1e-8
        tc: Counter[str] = Counter()
        ac: Counter[str] = Counter()
        for idx in members:
            for t in tags_exp[int(idx)]:
                tc[t] += 1
            ac[songs_exp[int(idx)]["artist"]] += 1
        top_t = [_pretty_tag(t) for t, _ in tc.most_common(3)]
        top_a = [a for a, _ in ac.most_common(3)]
        clusters.append(
            {
                "id": c,
                "name": " / ".join(top_t[:2]) if top_t else (top_a[0] if top_a else f"Region {c + 1}"),
                "color": palette[c % len(palette)],
                "count": int(len(members)),
                "topTags": top_t,
                "topArtists": top_a,
                "centroid": [round(float(x), 5) for x in cent],
            }
        )

    # Archetypal 2026 Listeners
    sampled_users = rng.sample(cohort_users, k=min(2000, len(cohort_users)))
    u_vecs_np = np.stack([encode_user_final(u["items"]) for u in sampled_users], axis=0)
    u_km = MiniBatchKMeans(n_clusters=14, random_state=cfg.seed, n_init=8)
    u_labels = u_km.fit_predict(u_vecs_np)
    archetypes: list[dict[str, Any]] = []
    for a_idx in range(14):
        um = np.where(u_labels == a_idx)[0]
        if len(um) < 5:
            continue
        cent = u_vecs_np[um].mean(axis=0)
        cent /= np.linalg.norm(cent) + 1e-8
        near = np.argsort(-(song_vecs @ cent))[:20]
        tc = Counter()
        ac = Counter()
        for sid in near:
            for t in tags_exp[int(sid)]:
                tc[t] += 1
            ac[songs_exp[int(sid)]["artist"]] += 1
        top_t = [_pretty_tag(t) for t, _ in tc.most_common(2)]
        top_a = [a for a, _ in ac.most_common(3)]
        archetypes.append(
            {
                "id": f"arch_{a_idx}",
                "name": f"{' & '.join(top_t) if top_t else (top_a[0] if top_a else f'Listener {a_idx+1}')} Listener",
                "cohortSize": int(len(um)),
                "topArtists": top_a,
                "vector": [round(float(x), 5) for x in cent],
            }
        )

    print(f"Computing 2D cosine t-SNE constellation for {n_exp:,} exported songs...", flush=True)
    tsne = TSNE(
        n_components=2,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        perplexity=40,
        max_iter=650,
        random_state=cfg.seed,
    )
    coords_2d = tsne.fit_transform(song_vecs).astype(np.float32)
    coords_2d -= coords_2d.mean(axis=0, keepdims=True)
    scale = float(np.percentile(np.abs(coords_2d), 99) + 1e-6)
    coords_2d = np.clip(coords_2d / scale, -1.05, 1.05)

    np.save(cfg.artifacts_dir / "song_embeddings.npy", song_vecs)
    np.save(cfg.artifacts_dir / "coords_2d.npy", coords_2d)
    torch.save(best_model.state_dict(), cfg.artifacts_dir / "model_v3.pt")

    enriched_songs: list[dict[str, Any]] = []
    for i, s in enumerate(songs_exp):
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
                "tags": [_pretty_tag(t) for t in tags_exp[i][:6]],
                "cluster": int(cluster_ids[i]),
                "x": round(float(coords_2d[i, 0]), 4),
                "y": round(float(coords_2d[i, 1]), 4),
                "inLibrary": i in lib_exp,
                "isLiked": i in liked_exp,
                "hasAudio": bool(audio_mask_exp[i]),
            }
        )

    exp_vid_to_idx = {s["videoId"]: s["id"] for s in enriched_songs}
    imported_playlists = []
    for pl in user_lib.get("playlists", []):
        sids = list(dict.fromkeys(exp_vid_to_idx[v] for v in pl.get("videoIds", []) if v in exp_vid_to_idx))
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
        "version": f"v3-{winner_name}",
        "winner": winner_name,
        "dim": cfg.dim,
        "hiddenDim": cfg.hidden_dim,
        "epochs": cfg.final_epochs,
        "device": str(device),
        "dataset": {
            "totalCatalogSongs": num_songs,
            "exportedCatalogSongs": n_exp,
            "numArtists": len(artist_vocab),
            "numTrainingUsers": len(users_train),
            "numListenBrainzUsers": lb_matched_users,
            "exactTrackHits": exact_track_hits_total,
            "numCommunityCurators": sum(1 for u in users_train if u["source"] == "ytm_pl"),
            "numLastfmUsers": lfm_matched,
            "numCoOccurrencePairs": len(co_pairs),
            "directAudioSongs": int(audio_mask.sum()),
            "directAudioPct": round(100.0 * float(audio_mask.mean()), 2),
            "nickLikedCount": len(liked_set),
            "nickLibraryTotal": len(library_set),
            "nickUnseenArtistHeldOut": len(nick_unseen_artist_val_ids),
            "nickUnseenArtistsCount": len(val_unseen_artists),
            "nickUnseenTrackHeldOut": len(nick_track_val_ids),
        },
        "geometry": {
            "effectiveRank": round(eff_rank, 2),
            "meanPairwiseCosine": round(mean_pw_cos, 4),
            "int8QuantCosineError": round(quant_err, 6),
        },
        "evalNickUnseenArtist": {k: v["nickUnseenArtist"] for k, v in ablations.items()},
        "evalNickHeldOut": {k: v["nickUnseenTrack"] for k, v in ablations.items()},
        "evalMultiUserCohort": {k: v["multiUserCohort"] for k, v in ablations.items()},
        "evalSteeringCalibration": steering_bench,
        "evalAudioSteeringCalibration": audio_steering_bench,
    }

    space_data = {
        "dim": cfg.dim,
        "homeVector": [round(float(x), 5) for x in home_vector],
        "tasteFacets": taste_facets,
        "pcaAxes": pca_axes,
        "conceptAxes": concept_axes,
        "clusters": clusters,
        "archetypes": archetypes,
        "importedPlaylists": imported_playlists,
        "metrics": eval_report,
    }

    (cfg.artifacts_dir / "songs_enriched.json").write_text(json.dumps(enriched_songs), encoding="utf-8")
    (cfg.artifacts_dir / "space.json").write_text(json.dumps(space_data), encoding="utf-8")
    (cfg.artifacts_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    return eval_report
