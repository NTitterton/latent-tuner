"""Full-scale multimodal 256-D user-song embedder (CLAP audio + BGE text + ListenBrainz 2026 + YTM graph)."""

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

from latent_tuner.audio_embed import SONIC_PROMPTS
from latent_tuner.listenbrainz import normalize_track_title
from latent_tuner.public_data import normalize_artist_name
from latent_tuner.train import (
    CONCEPT_DEFINITIONS,
    _compute_effective_rank,
    _eval_ranking,
    _pretty_tag,
)

TEXT_MODEL_ID = "BAAI/bge-small-en-v1.5"


@dataclass
class TrainV2Config:
    raw_dir: Path = Path("data/raw")
    public_dir: Path = Path("data/public")
    artifacts_dir: Path = Path("artifacts")
    epochs: int = 65
    dim: int = 256
    hidden_dim: int = 768
    batch_size: int = 512
    lr: float = 1.8e-3
    weight_decay: float = 2e-4
    max_export_songs: int = 26_000
    seed: int = 42


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.net(x)


class MultimodalLatentEmbedder(nn.Module):
    """Full-capacity multimodal two-tower embedder fusing CLAP audio, BGE text, and 24k-user collaborative graph."""

    def __init__(
        self,
        num_songs: int,
        num_artists: int,
        audio_dim: int,
        text_dim: int,
        num_tags: int,
        num_sonic: int,
        dim: int = 256,
        hidden_dim: int = 768,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim

        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.artist_emb = nn.Embedding(num_artists, 256)
        self.artist_proj = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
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

        # Dedicated audio-only target projector for cross-modal distillation
        self.audio_distill = nn.Sequential(
            nn.Linear(audio_dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # 4-head multi-query attention User Tower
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

        # Auxiliary heads: genre/tag classification + continuous CLAP sonic regression
        self.tag_head = nn.Linear(dim, num_tags)
        self.sonic_head = nn.Linear(dim, num_sonic)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.08)))

    def encode_songs(
        self,
        song_ids: torch.Tensor,
        artist_ids: torch.Tensor,
        audio_feats: torch.Tensor,
        has_audio: torch.Tensor,
        text_feats: torch.Tensor,
        modality_dropout: bool = False,
    ) -> torch.Tensor:
        a_in = audio_feats
        a_flag = has_audio.unsqueeze(-1).float()
        a_emb = self.artist_proj(self.artist_emb(artist_ids))
        s_res = self.song_res(song_ids)

        if modality_dropout and self.training:
            bsz = song_ids.size(0)
            dev = song_ids.device
            # Artist-ID dropout (35%) forces unseen-artist generalization via audio + text + co-occurrence!
            keep_artist = (torch.rand(bsz, 1, device=dev) > 0.35).float()
            a_emb = a_emb * keep_artist
            # Song-ID residual dropout (55%) prevents seen songs drifting off the shared multimodal manifold!
            keep_song = (torch.rand(bsz, 1, device=dev) > 0.55).float()
            s_res = s_res * keep_song
            # Audio dropout (15%) teaches text+collab branch to predict sonic space for audio-less tracks
            keep_aud = (torch.rand(bsz, 1, device=dev) > 0.15).float()
            a_in = a_in * keep_aud
            a_flag = a_flag * keep_aud

        h_audio = self.audio_proj(torch.cat([a_in, a_flag], dim=-1))
        h_text = self.text_proj(text_feats)
        h = h_audio + h_text + 0.70 * a_emb + 0.25 * s_res
        out = self.fusion_blocks(h)
        return F.normalize(out, p=2, dim=-1)

    def encode_user_batch(
        self,
        song_table: torch.Tensor,
        hist_indices: torch.Tensor,
        hist_weights: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode [B, L] padded user histories using 4-head taste attention + weighted centroid residual."""
        vecs = song_table[hist_indices]  # [B, L, D]
        w_masked = hist_weights * hist_mask.float()
        w_norm = w_masked / w_masked.sum(dim=1, keepdim=True).clamp(min=1e-6)
        base_pool = F.normalize(torch.sum(vecs * w_norm.unsqueeze(-1), dim=1), p=2, dim=-1)

        # 4-head cross-attention over history
        keys = F.normalize(self.user_k(vecs), p=2, dim=-1)  # [B, L, D]
        vals = self.user_v(vecs)  # [B, L, D]
        # [B, 4, L]
        logits = torch.einsum("hd,bld->bhl", F.normalize(self.user_q, p=2, dim=-1), keys) * 4.0
        logits = logits + torch.log(hist_weights.clamp(min=1e-4)).unsqueeze(1)
        logits = logits.masked_fill(~hist_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(logits, dim=-1)  # [B, 4, L]
        heads = torch.einsum("bhl,bld->bhd", attn, vals).reshape(vecs.size(0), -1)  # [B, 4D]

        refined = base_pool + 0.35 * self.user_out(heads)
        return F.normalize(refined, p=2, dim=-1)


def _masked_infonce(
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


def _pad_histories(
    histories: list[tuple[list[int], list[float]]],
    max_len: int,
    device: torch.device,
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


def _compute_text_embeddings(
    songs: list[dict[str, Any]],
    song_tags_list: list[list[str]],
    device: torch.device,
    cache_path: Path,
) -> np.ndarray:
    """Compute 384-D pretrained semantic text embeddings (BGE-small) with SVD fallback."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(songs):
            print(f"Using cached text embeddings {arr.shape} from {cache_path}", flush=True)
            return arr.astype(np.float32)

    texts = []
    for i, s in enumerate(songs):
        tags_str = ", ".join(song_tags_list[i][:8])
        yr = str(s.get("year") or "")
        alb = s.get("album") or ""
        texts.append(f"{s['title']} by {s['artist']} | {alb} | {tags_str} {yr}".strip())

    try:
        from sentence_transformers import SentenceTransformer

        print(f"Computing semantic text embeddings with {TEXT_MODEL_ID} on {device}...", flush=True)
        st = SentenceTransformer(TEXT_MODEL_ID, device=str(device))
        embs = st.encode(
            texts,
            batch_size=256,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(cache_path, embs.astype(np.float16))
        return embs
    except Exception as exc:
        print(f"SentenceTransformer unavailable ({exc}), falling back to TF-IDF+SVD.", flush=True)
        tfidf = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        x = tfidf.fit_transform(texts)
        svd = TruncatedSVD(n_components=min(256, x.shape[1] - 1), random_state=42)
        embs = svd.fit_transform(x).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        return embs


def train_v2_embedder(cfg: TrainV2Config) -> dict[str, Any]:
    """Full GPU multimodal training, 4-benchmark evaluation, and calibrated web-ready artifact generation."""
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
    lb_path = cfg.public_dir / "listenbrainz_2026.json"
    lfm_data = json.loads(lfm_path.read_text(encoding="utf-8")) if lfm_path.exists() else {}
    lb_data = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.exists() else {}

    songs_raw: list[dict[str, Any]] = ytm_cat["songs"]
    num_songs = len(songs_raw)
    vid_to_idx: dict[str, int] = {s["videoId"]: i for i, s in enumerate(songs_raw)}
    artist_tags_map: dict[str, list[str]] = lfm_data.get("artistTags", {})

    # Build artist & exact track indices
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

    # Load CLAP audio embeddings & sonic scores (with artist-level imputation for audio-less songs)
    audio_dir = cfg.artifacts_dir / "audio"
    if (audio_dir / "clap_embeddings.npy").exists():
        clap_raw = np.load(audio_dir / "clap_embeddings.npy").astype(np.float32)
        clap_mask = np.load(audio_dir / "clap_mask.npy").astype(bool)
        sonic_raw = np.load(audio_dir / "clap_sonic_scores.npy").astype(np.float32)
        audio_dim = int(clap_raw.shape[1])
        num_sonic = int(sonic_raw.shape[1])
        # Impute artist-mean CLAP vector for audio-less songs whose artist has audio (soft prior, flag=0.5)
        audio_feats = clap_raw.copy()
        audio_conf = clap_mask.astype(np.float32)
        artist_clap_sum: dict[str, np.ndarray] = {}
        artist_clap_cnt: Counter[str] = Counter()
        for i in range(num_songs):
            if clap_mask[i]:
                pa = song_primary_artist[i]
                if pa not in artist_clap_sum:
                    artist_clap_sum[pa] = clap_raw[i].copy()
                else:
                    artist_clap_sum[pa] += clap_raw[i]
                artist_clap_cnt[pa] += 1
        imputed_cnt = 0
        for i in range(num_songs):
            if not clap_mask[i]:
                pa = song_primary_artist[i]
                if pa in artist_clap_sum:
                    v = artist_clap_sum[pa] / artist_clap_cnt[pa]
                    audio_feats[i] = v / (np.linalg.norm(v) + 1e-8)
                    audio_conf[i] = 0.5
                    imputed_cnt += 1
        print(
            f"Loaded CLAP audio: {int(clap_mask.sum()):,}/{num_songs:,} direct audio + "
            f"{imputed_cnt:,} artist-imputed ({100*(clap_mask.sum()+imputed_cnt)/num_songs:.1f}% total sonic coverage).",
            flush=True,
        )
    else:
        print("Warning: CLAP audio embeddings not found; using zero audio branch.", flush=True)
        audio_dim = 512
        num_sonic = len(SONIC_PROMPTS)
        audio_feats = np.zeros((num_songs, audio_dim), dtype=np.float32)
        clap_mask = np.zeros(num_songs, dtype=bool)
        audio_conf = np.zeros(num_songs, dtype=np.float32)
        sonic_raw = np.zeros((num_songs, num_sonic), dtype=np.float32)

    # Standardize sonic scores on embedded tracks so regression targets are zero-mean unit-var
    if clap_mask.any():
        s_mean = sonic_raw[clap_mask].mean(axis=0, keepdims=True)
        s_std = sonic_raw[clap_mask].std(axis=0, keepdims=True) + 1e-6
        sonic_targets = np.where(clap_mask[:, None], (sonic_raw - s_mean) / s_std, 0.0).astype(np.float32)
    else:
        sonic_targets = sonic_raw

    # Enrich tags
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

    # Pretrained BGE semantic text embeddings
    text_feats = _compute_text_embeddings(
        songs_raw, song_tags_list, device, cfg.artifacts_dir / "text_bge_embeddings.npy"
    )
    text_unit = text_feats / (np.linalg.norm(text_feats, axis=1, keepdims=True) + 1e-8)

    # Assemble Nick's personal tracks & weights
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

    # STRICT BENCHMARK 1: Hold out 25% of Nick's UNIQUE ARTISTS completely!
    nick_by_artist: dict[str, list[int]] = defaultdict(list)
    for sid in sorted(nick_weights.keys()):
        nick_by_artist[song_primary_artist[sid]].append(sid)
    nick_artists_list = sorted(nick_by_artist.keys())
    rng.shuffle(nick_artists_list)
    n_val_artists = max(1, int(0.25 * len(nick_artists_list)))
    val_unseen_artists = set(nick_artists_list[:n_val_artists])
    nick_unseen_artist_val_ids = {
        sid for a in val_unseen_artists for sid in nick_by_artist[a]
    }
    remaining_nick_ids = [sid for sid in sorted(nick_weights.keys()) if sid not in nick_unseen_artist_val_ids]

    # BENCHMARK 2: Standard 20% unseen-track holdout from remaining Nick tracks
    rng.shuffle(remaining_nick_ids)
    n_val_track = max(1, int(0.20 * len(remaining_nick_ids)))
    nick_track_val_ids = set(remaining_nick_ids[:n_val_track])
    nick_train_items = [(sid, nick_weights[sid]) for sid in remaining_nick_ids[n_val_track:]]
    nick_all_val_ids = nick_unseen_artist_val_ids | nick_track_val_ids

    # Assemble ALL 23,800+ modern multi-user training & validation profiles
    users_train: list[dict[str, Any]] = []
    users_val_cohort: list[tuple[list[tuple[int, float]], set[int]]] = []
    song_degree = np.zeros(num_songs, dtype=np.int32)

    if len(nick_train_items) >= 4:
        users_train.append({"id": "nick", "source": "nick", "items": nick_train_items})

    # 1) YouTube Music community playlists (606 real modern curators)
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

    # 2) ListenBrainz 2026 users (exact track matches + artist-level listens!)
    lb_matched_users = 0
    for u in lb_data.get("users", []):
        item_w: dict[int, float] = {}
        # Exact (artist, track) hits get strongest weight
        for trk in u.get("tracks", []):
            sid = track_key_to_song.get((trk["a"], trk["t"]))
            if sid is not None:
                item_w[sid] = max(item_w.get(sid, 0.0), 2.5 * math.log1p(float(trk["w"])))
        # Artist-level listens map onto up to 2 representative tracks per artist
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
        # Validate on 400 ListenBrainz users using ARTIST-GROUPED split so cohort eval also tests cross-artist!
        if len(users_val_cohort) < 500 and len(items) >= 12 and rng.random() < 0.05:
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

    # 3) Last.fm 2K users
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

    # Song-song co-occurrence pairs (strictly excluding Nick's val songs from personal sessions!)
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
        f"v2 Dataset ready: {num_songs:,} songs, {len(artist_vocab):,} artists, "
        f"{len(users_train):,} training users ({lb_matched_users:,} ListenBrainz 2026, "
        f"{sum(1 for u in users_train if u['source'] == 'ytm_pl'):,} YTM curators, "
        f"{lfm_matched:,} Last.fm, 1 personal), {len(co_pairs):,} co-occurrence pairs, "
        f"{len(users_val_cohort)} val cohort users.",
        flush=True,
    )

    # Evaluate baselines on BOTH Nick Unseen-Artist Holdout AND Multi-User Cohort!
    nick_train_set = {s for s, _ in nick_train_items}
    # For strict unseen-artist eval: mask ALL songs by Nick's training artists + Nick's track-val songs
    # so only brand-new artists (including Nick's 160 held-out unseen artists!) compete!
    nick_seen_artists = {song_primary_artist[s] for s in nick_train_set}
    unseen_artist_mask = {
        i for i in range(num_songs) if song_primary_artist[i] in nick_seen_artists
    } | nick_track_val_ids

    def eval_embedding_matrix(
        mat: np.ndarray,
        user_encoder: Any,
    ) -> dict[str, dict[str, float]]:
        u_nick = user_encoder(nick_train_items, mat)
        m_unseen_art = _eval_ranking(u_nick, mat, unseen_artist_mask, nick_unseen_artist_val_ids)
        m_unseen_trk = _eval_ranking(u_nick, mat, nick_train_set | nick_unseen_artist_val_ids, nick_track_val_ids)
        c_list = [
            _eval_ranking(user_encoder(tr, mat), mat, {s for s, _ in tr}, vs)
            for tr, vs in users_val_cohort
        ]
        m_cohort = {
            k: float(np.mean([m[k] for m in c_list])) if c_list else 0.0
            for k in ("recall20", "recall50", "ndcg20", "mrr")
        }
        return {
            "nickUnseenArtist": {k: round(v, 4) for k, v in m_unseen_art.items()},
            "nickUnseenTrack": {k: round(v, 4) for k, v in m_unseen_trk.items()},
            "multiUserCohort": {k: round(v, 4) for k, v in m_cohort.items()},
        }

    def mean_user_enc(items: list[tuple[int, float]], mat: np.ndarray) -> np.ndarray:
        sids = [s for s, _ in items]
        wts = np.array([w for _, w in items], dtype=np.float32)
        v = (mat[sids] * wts[:, None]).sum(axis=0)
        return v / (np.linalg.norm(v) + 1e-8)

    rand_mat = np.random.default_rng(cfg.seed).standard_normal((num_songs, cfg.dim)).astype(np.float32)
    rand_mat /= np.linalg.norm(rand_mat, axis=1, keepdims=True) + 1e-8
    baselines = {
        "random": eval_embedding_matrix(rand_mat, mean_user_enc),
        "textBgeOnly": eval_embedding_matrix(text_unit, mean_user_enc),
    }
    if clap_mask.any():
        clap_unit = audio_feats / (np.linalg.norm(audio_feats, axis=1, keepdims=True) + 1e-8)
        baselines["clapAudioOnly"] = eval_embedding_matrix(clap_unit, mean_user_enc)

    print(f"Baselines (Nick Unseen-Artist Recall@50 / NDCG@20): {json.dumps({k: v['nickUnseenArtist'] for k, v in baselines.items()})}", flush=True)
    print(f"Baselines (Multi-User Cohort): {json.dumps({k: v['multiUserCohort'] for k, v in baselines.items()})}", flush=True)

    # Move dataset tensors to GPU
    model = MultimodalLatentEmbedder(
        num_songs=num_songs,
        num_artists=len(artist_vocab),
        audio_dim=audio_dim,
        text_dim=text_feats.shape[1],
        num_tags=tag_matrix.shape[1],
        num_sonic=num_sonic,
        dim=cfg.dim,
        hidden_dim=cfg.hidden_dim,
    ).to(device)

    all_song_ids_t = torch.arange(num_songs, dtype=torch.long, device=device)
    all_artist_ids_t = torch.tensor(song_artist_idx, dtype=torch.long, device=device)
    all_audio_t = torch.tensor(audio_feats, dtype=torch.float32, device=device)
    all_audio_conf_t = torch.tensor(audio_conf, dtype=torch.float32, device=device)
    all_clap_mask_t = torch.tensor(clap_mask, dtype=torch.bool, device=device)
    all_text_t = torch.tensor(text_feats, dtype=torch.float32, device=device)
    all_tags_t = torch.tensor(tag_matrix, dtype=torch.float32, device=device)
    all_sonic_t = torch.tensor(sonic_targets, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=8e-5)

    nick_user = next((u for u in users_train if u["source"] == "nick"), None)
    cohort_users = [u for u in users_train if u["source"] != "nick"]
    for u in users_train:
        u["item_set"] = {s for s, _ in u["items"]}

    steps_per_epoch = 120
    pair_cursor = 0
    use_amp = device.type == "cuda"

    print(
        f"Training MultimodalLatentEmbedder ({cfg.dim}-D, hidden={cfg.hidden_dim}) on {device} "
        f"for {cfg.epochs} epochs x {steps_per_epoch} steps (batch={cfg.batch_size})...",
        flush=True,
    )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot_loss = tot_us = tot_ss = tot_aud = 0.0

        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            include_nick = nick_user is not None and rng.random() < 0.45
            n_c = min(cfg.batch_size - (1 if include_nick else 0), len(cohort_users))
            u_batch = rng.sample(cohort_users, k=n_c)
            if include_nick and nick_user is not None:
                u_batch.append(nick_user)

            histories: list[tuple[list[int], list[float]]] = []
            pos_songs: list[int] = []
            for u in u_batch:
                items = u["items"]
                p_i = rng.randrange(len(items))
                pos_sid = items[p_i][0]
                ctx = [items[j] for j in range(len(items)) if j != p_i]
                if len(ctx) > 4:
                    keep = max(3, int(len(ctx) * rng.uniform(0.55, 0.90)))
                    ctx = rng.sample(ctx, k=min(keep, 64))
                histories.append(([s for s, _ in ctx], [w for _, w in ctx]))
                pos_songs.append(pos_sid)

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
                rng.shuffle(co_pairs)
                pair_cursor = 0
            bp = co_pairs[pair_cursor : pair_cursor + cfg.batch_size]
            pair_cursor += cfg.batch_size
            a_t = torch.tensor([p[0] for p in bp], dtype=torch.long, device=device)
            b_t = torch.tensor([p[1] for p in bp], dtype=torch.long, device=device)

            aux_idx = torch.randint(0, num_songs, (512,), device=device)
            uni_idx = torch.randint(0, num_songs, (256,), device=device)

            flat = torch.cat([h_idx.reshape(-1), pos_t, a_t, b_t, aux_idx, uni_idx])
            uniq_ids, inv = torch.unique(flat, return_inverse=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logit_scale = model.log_temp.exp().clamp(max=35.0)
                sub_vecs = model.encode_songs(
                    uniq_ids,
                    all_artist_ids_t[uniq_ids],
                    all_audio_t[uniq_ids],
                    all_audio_conf_t[uniq_ids],
                    all_text_t[uniq_ids],
                    modality_dropout=True,
                )

                o0 = h_idx.numel()
                o1 = o0 + pos_t.numel()
                o2 = o1 + a_t.numel()
                o3 = o2 + b_t.numel()
                o4 = o3 + aux_idx.numel()

                h_loc = inv[:o0].reshape(h_idx.shape)
                p_loc = inv[o0:o1]
                a_loc = inv[o1:o2]
                b_loc = inv[o2:o3]
                aux_loc = inv[o3:o4]
                uni_loc = inv[o4:]

                u_vecs = model.encode_user_batch(sub_vecs, h_loc, h_wts, h_mask)
                loss_us = _masked_infonce(u_vecs, sub_vecs[p_loc], logit_scale, false_neg_mask=fn_mask)
                loss_ss = _masked_infonce(sub_vecs[a_loc], sub_vecs[b_loc], logit_scale)
                loss_tag = F.binary_cross_entropy_with_logits(
                    model.tag_head(sub_vecs[aux_loc]), all_tags_t[aux_idx]
                )

                # Cross-modal CLAP audio alignment + continuous sonic attribute prediction
                aux_has_clap = all_clap_mask_t[aux_idx]
                if aux_has_clap.any():
                    aud_vecs = sub_vecs[aux_loc][aux_has_clap]
                    aud_target = F.normalize(
                        model.audio_distill(all_audio_t[aux_idx][aux_has_clap]), p=2, dim=-1
                    )
                    loss_aud = (1.0 - (aud_vecs * aud_target).sum(dim=-1)).mean()
                    loss_sonic = F.mse_loss(
                        model.sonic_head(aud_vecs), all_sonic_t[aux_idx][aux_has_clap]
                    )
                else:
                    loss_aud = torch.tensor(0.0, device=device)
                    loss_sonic = torch.tensor(0.0, device=device)

                loss_uni = _uniformity_loss(sub_vecs[uni_loc].float())
                loss = (
                    loss_us
                    + 0.70 * loss_ss
                    + 0.45 * loss_tag
                    + 0.30 * loss_aud
                    + 0.25 * loss_sonic
                    + 0.07 * loss_uni
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tot_loss += float(loss.item())
            tot_us += float(loss_us.item())
            tot_ss += float(loss_ss.item())
            tot_aud += float(loss_aud.item())

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(
                f"  Epoch {epoch:02d}/{cfg.epochs} | loss={tot_loss/steps_per_epoch:.4f} "
                f"us={tot_us/steps_per_epoch:.4f} ss={tot_ss/steps_per_epoch:.4f} "
                f"aud={tot_aud/steps_per_epoch:.4f}",
                flush=True,
            )

    # Encode full 44,151 catalog cleanly in chunks
    model.eval()
    song_vecs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, num_songs, 4096):
            end = min(start + 4096, num_songs)
            s_slice = all_song_ids_t[start:end]
            v = model.encode_songs(
                s_slice,
                all_artist_ids_t[start:end],
                all_audio_t[start:end],
                all_audio_conf_t[start:end],
                all_text_t[start:end],
                modality_dropout=False,
            )
            song_vecs_list.append(v.cpu().numpy().astype(np.float32))
    song_vecs_full = np.concatenate(song_vecs_list, axis=0)
    song_vecs_t_full = torch.tensor(song_vecs_full, dtype=torch.float32, device=device)

    def encode_user_model(items: list[tuple[int, float]], _mat: np.ndarray | None = None) -> np.ndarray:
        if not items:
            v = song_vecs_full.mean(axis=0)
            return v / (np.linalg.norm(v) + 1e-8)
        ordered = sorted(items, key=lambda x: -x[1])
        h_i, h_w, h_m = _pad_histories(
            [([s for s, _ in ordered], [w for _, w in ordered])],
            max_len=len(ordered),
            device=device,
        )
        with torch.no_grad():
            uv = model.encode_user_batch(song_vecs_t_full, h_i, h_w, h_m)[0].cpu().numpy()
        return uv.astype(np.float32)

    trained_eval = eval_embedding_matrix(song_vecs_full, encode_user_model)
    print(f"TRAINED v2 Multimodal 256-D: {json.dumps(trained_eval)}", flush=True)

    # Production home vector uses ALL of Nick's tracks
    nick_full_items = [(sid, nick_weights[sid]) for sid in sorted(nick_weights.keys())]
    home_vector = encode_user_model(nick_full_items)

    # Select curated high-signal browser catalog (up to max_export_songs, keeping ALL personal + audio + high-degree!)
    if num_songs > cfg.max_export_songs:
        priority_scores = (
            (np.array([1 if i in library_set else 0 for i in range(num_songs)]) * 1_000_000)
            + (clap_mask.astype(np.int32) * 5_000)
            + song_degree * 10
        )
        keep_indices = np.argsort(-priority_scores)[: cfg.max_export_songs]
        keep_indices = np.sort(keep_indices)
    else:
        keep_indices = np.arange(num_songs)

    old_to_new = {int(old): new for new, old in enumerate(keep_indices)}
    song_vecs = song_vecs_full[keep_indices]
    songs_exp = [songs_raw[int(i)] for i in keep_indices]
    tags_exp = [song_tags_list[int(i)] for i in keep_indices]
    clap_mask_exp = clap_mask[keep_indices]
    sonic_exp = sonic_targets[keep_indices]
    n_exp = len(songs_exp)
    lib_exp = {old_to_new[i] for i in library_set if i in old_to_new}
    liked_exp = {old_to_new[i] for i in liked_set if i in old_to_new}

    # Quantization & geometry metrics
    max_abs = np.max(np.abs(song_vecs), axis=1, keepdims=True) + 1e-8
    q_i8 = np.clip(np.round((song_vecs / max_abs) * 127.0), -127, 127).astype(np.int8)
    deq = q_i8.astype(np.float32) * (max_abs / 127.0)
    deq /= np.linalg.norm(deq, axis=1, keepdims=True) + 1e-8
    quant_err = float(np.mean(1.0 - np.sum(song_vecs * deq, axis=1)))

    s_idx = np.random.default_rng(cfg.seed).choice(n_exp, size=min(1500, n_exp), replace=False)
    s_sim = song_vecs[s_idx] @ song_vecs[s_idx].T
    mean_pw_cos = float((s_sim.sum() - len(s_idx)) / (len(s_idx) * (len(s_idx) - 1)))
    eff_rank = _compute_effective_rank(song_vecs)

    # Personal Taste Facets (Sub-Homes): cluster Nick's library tracks into 5 distinct taste modes
    taste_facets: list[dict[str, Any]] = []
    lib_list = sorted(lib_exp)
    if len(lib_list) >= 25:
        n_facets = min(5, max(3, len(lib_list) // 80))
        km_f = MiniBatchKMeans(n_clusters=n_facets, random_state=cfg.seed, n_init=8)
        f_labels = km_f.fit_predict(song_vecs[lib_list])
        for f_id in range(n_facets):
            f_mem = [lib_list[j] for j in range(len(lib_list)) if f_labels[j] == f_id]
            if len(f_mem) < 5:
                continue
            fc = song_vecs[f_mem].mean(axis=0)
            fc /= np.linalg.norm(fc) + 1e-8
            ac: Counter[str] = Counter()
            tc: Counter[str] = Counter()
            for idx in f_mem:
                ac[songs_exp[idx]["artist"]] += 1
                for t in tags_exp[idx]:
                    tc[t] += 1
            top_a = [a for a, _ in ac.most_common(4)]
            top_t = [_pretty_tag(t) for t, _ in tc.most_common(2)]
            fname = " / ".join(top_t) if top_t else f"{top_a[0]} Vibe"
            taste_facets.append(
                {
                    "id": f"facet_{f_id}",
                    "name": fname,
                    "count": len(f_mem),
                    "topArtists": top_a,
                    "vector": [round(float(x), 5) for x in fc],
                }
            )
        taste_facets.sort(key=lambda x: -x["count"])

    # Top-20 PCA axes
    pca_k = min(20, cfg.dim, n_exp - 1)
    pca = PCA(n_components=pca_k, random_state=cfg.seed)
    proj_pca = pca.fit_transform(song_vecs)
    pca_axes: list[dict[str, Any]] = []
    for k in range(pca_k):
        vec = pca.components_[k].astype(np.float32)
        vec /= np.linalg.norm(vec) + 1e-8
        sc = proj_pca[:, k]
        pos_idx = np.argsort(-sc)[:50]
        neg_idx = np.argsort(sc)[:50]

        def pole_summary(indices: np.ndarray) -> dict[str, Any]:
            tc: Counter[str] = Counter()
            ac: Counter[str] = Counter()
            for idx in indices:
                for t in tags_exp[int(idx)]:
                    tc[t] += 1
                ac[songs_exp[int(idx)]["artist"]] += 1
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

    # Calibrated Concept Steering Axes (BOTH linear probe + geodesic manifold centroid!)
    concept_axes: list[dict[str, Any]] = []
    steering_bench: dict[str, dict[str, float]] = {}

    def _slerp_np(u0: np.ndarray, u1: np.ndarray, t: float) -> np.ndarray:
        c = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
        om = math.acos(c)
        if om < 1e-4:
            v = (1 - t) * u0 + t * u1
        else:
            v = (math.sin((1 - t) * om) * u0 + math.sin(t * om) * u1) / math.sin(om)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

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

        # Manifold centroid of top-200 highest-probability exemplars in S^255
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

        # Benchmark 4: Steering calibration check (purity@10 when slerping from Home toward concept)
        if cid in ("jazz_soul", "classical", "ambient", "breakcore", "folk", "metal", "hiphop", "shoegaze"):
            pur45 = float(y[np.argsort(-(song_vecs @ _slerp_np(home_vector, cent, 0.45)))[:10]].mean())
            pur70 = float(y[np.argsort(-(song_vecs @ _slerp_np(home_vector, cent, 0.70)))[:10]].mean())
            steering_bench[cid] = {"purity10_at_45pct": round(pur45, 2), "purity10_at_70pct": round(pur70, 2)}

    # Add real-audio CLAP Sonic Steering Axes!
    sonic_axis_ids = {
        "sonic_energetic", "sonic_chill", "sonic_aggressive", "sonic_acoustic",
        "sonic_dreamy", "sonic_melancholic", "sonic_instrumental", "sonic_bright",
    }
    if clap_mask_exp.sum() >= 200:
        emb_idx = np.where(clap_mask_exp)[0]
        for j, (sid_name, s_label, _prompt) in enumerate(SONIC_PROMPTS):
            if sid_name not in sonic_axis_ids:
                continue
            vals = sonic_exp[emb_idx, j]
            hi_thr = float(np.percentile(vals, 85))
            lo_thr = float(np.percentile(vals, 25))
            pos_m = emb_idx[vals >= hi_thr]
            neg_m = emb_idx[vals <= lo_thr]
            if len(pos_m) < 40 or len(neg_m) < 40:
                continue
            cent_pos = song_vecs[pos_m].mean(axis=0)
            cent_pos /= np.linalg.norm(cent_pos) + 1e-8
            cent_neg = song_vecs[neg_m].mean(axis=0)
            cent_neg /= np.linalg.norm(cent_neg) + 1e-8
            dir_v = cent_pos - cent_neg
            dir_v /= np.linalg.norm(dir_v) + 1e-8
            y_bin = np.concatenate([np.ones(len(pos_m)), np.zeros(len(neg_m))])
            sc_bin = np.concatenate([song_vecs[pos_m] @ dir_v, song_vecs[neg_m] @ dir_v])
            auc = float(roc_auc_score(y_bin, sc_bin))
            top_ex = np.argsort(-(song_vecs @ cent_pos))[:4]
            concept_axes.append(
                {
                    "id": sid_name,
                    "name": f"Audio: {s_label}",
                    "kind": "audio",
                    "auc": round(auc, 3),
                    "count": int(len(pos_m)),
                    "examples": [f"{songs_exp[int(i)]['title']} — {songs_exp[int(i)]['artist']}" for i in top_ex],
                    "vector": [round(float(x), 5) for x in dir_v],
                    "centroid": [round(float(x), 5) for x in cent_pos],
                }
            )

    # K-Means clusters (16 regions)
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
        cname = " / ".join(top_t[:2]) if top_t else (top_a[0] if top_a else f"Region {c + 1}")
        clusters.append(
            {
                "id": c,
                "name": cname,
                "color": palette[c % len(palette)],
                "count": int(len(members)),
                "topTags": top_t,
                "topArtists": top_a,
                "centroid": [round(float(x), 5) for x in cent],
            }
        )

    # Archetypal listeners from 2026 ListenBrainz + YTM curators (sample 1500 real users)
    sampled_users = rng.sample(cohort_users, k=min(1500, len(cohort_users)))
    u_vecs_np = np.stack([encode_user_model(u["items"]) for u in sampled_users], axis=0)
    n_arch = 14
    u_km = MiniBatchKMeans(n_clusters=n_arch, random_state=cfg.seed, n_init=8)
    u_labels = u_km.fit_predict(u_vecs_np)
    archetypes: list[dict[str, Any]] = []
    for a_idx in range(n_arch):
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
        label = " & ".join(top_t) if top_t else (top_a[0] if top_a else f"Listener {a_idx + 1}")
        archetypes.append(
            {
                "id": f"arch_{a_idx}",
                "name": f"{label} Listener",
                "cohortSize": int(len(um)),
                "topArtists": top_a,
                "vector": [round(float(x), 5) for x in cent],
            }
        )

    # 2D Constellation Layout (fast Barnes-Hut PCA-initialized cosine t-SNE)
    print(f"Computing 2D constellation layout for {n_exp:,} exported songs...", flush=True)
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

    # Save exported artifacts
    np.save(cfg.artifacts_dir / "song_embeddings.npy", song_vecs)
    np.save(cfg.artifacts_dir / "coords_2d.npy", coords_2d)
    torch.save(model.state_dict(), cfg.artifacts_dir / "model_v2.pt")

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
                "hasAudio": bool(clap_mask_exp[i]),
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
        "version": "v2-multimodal-gpu",
        "dim": cfg.dim,
        "hiddenDim": cfg.hidden_dim,
        "epochs": cfg.epochs,
        "device": str(device),
        "dataset": {
            "totalCatalogSongs": num_songs,
            "exportedCatalogSongs": n_exp,
            "numArtists": len(artist_vocab),
            "numTrainingUsers": len(users_train),
            "numListenBrainzUsers": lb_matched_users,
            "numCommunityCurators": sum(1 for u in users_train if u["source"] == "ytm_pl"),
            "numLastfmUsers": lfm_matched,
            "numCoOccurrencePairs": len(co_pairs),
            "directAudioSongs": int(clap_mask.sum()),
            "directAudioPct": round(100.0 * float(clap_mask.mean()), 2),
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
        "evalNickUnseenArtist": {
            **{k: v["nickUnseenArtist"] for k, v in baselines.items()},
            "multimodal256d": trained_eval["nickUnseenArtist"],
        },
        "evalNickHeldOut": {
            **{k: v["nickUnseenTrack"] for k, v in baselines.items()},
            "multimodal256d": trained_eval["nickUnseenTrack"],
        },
        "evalMultiUserCohort": {
            **{k: v["multiUserCohort"] for k, v in baselines.items()},
            "multimodal256d": trained_eval["multiUserCohort"],
        },
        "evalSteeringCalibration": steering_bench,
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
