"""Streaming zero-expiry audio preview resolver + Dual GPU extractor (LAION-CLAP 512-D + AST 768-D)."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

from latent_tuner.audio_embed import (
    CLAP_MODEL_ID,
    SONIC_PROMPTS,
    TARGET_SR,
    TokenBucket,
    _decode_audio_clip,
    _title_match_score,
)
from latent_tuner.listenbrainz import normalize_track_title
from latent_tuner.public_data import normalize_artist_name

AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_SR = 16_000  # Exact 1/3 decimation from 48,000 Hz!


@dataclass
class AudioV3Config:
    raw_dir: Path = Path("data/raw")
    public_dir: Path = Path("data/public")
    out_dir: Path = Path("artifacts/audio_v3")
    max_artist_queries: int = 8500
    max_personal_track_queries: int = 800
    max_minutes: float = 25.0
    deezer_rps: float = 9.0
    lookup_workers: int = 4
    download_workers: int = 16
    gpu_batch_size: int = 64


def extract_dual_audio_streaming(cfg: AudioV3Config) -> dict[str, Any]:
    """Resolve Deezer previews and immediately download+embed via CLAP + AST before URL tokens expire."""
    from transformers import ASTFeatureExtractor, ASTModel, ClapModel, ClapProcessor

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ytm_cat = json.loads((cfg.raw_dir / "ytm_catalog.json").read_text(encoding="utf-8"))
    user_lib = json.loads((cfg.raw_dir / "user_library.json").read_text(encoding="utf-8"))
    lb_path = cfg.public_dir / "listenbrainz_2026_7d.json"
    if not lb_path.exists():
        lb_path = cfg.public_dir / "listenbrainz_2026.json"
    lb_data = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.exists() else {}

    songs: list[dict[str, Any]] = ytm_cat["songs"]
    num_songs = len(songs)
    vid_to_idx = {s["videoId"]: i for i, s in enumerate(songs)}

    personal_vids: set[str] = set()
    for t in user_lib.get("liked", []) + user_lib.get("history", []) + user_lib.get("library", []):
        personal_vids.add(t["videoId"])
    for pl in user_lib.get("playlists", []):
        personal_vids.update(pl.get("videoIds", []))

    bridge_artists = {b["artistNorm"] for b in lb_data.get("personalBridgeArtists", [])}

    # Load GPU models upfront so streaming consumers can push batches immediately
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Loading {CLAP_MODEL_ID} + {AST_MODEL_ID} on {device}...", flush=True)
    clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
    clap_model = ClapModel.from_pretrained(CLAP_MODEL_ID).to(device).eval()

    ast_feat = ASTFeatureExtractor.from_pretrained(AST_MODEL_ID)
    ast_model = ASTModel.from_pretrained(AST_MODEL_ID).to(device).eval()

    prompt_texts = [p[2] for p in SONIC_PROMPTS]
    with torch.no_grad():
        t_in = clap_proc(text=prompt_texts, return_tensors="pt", padding=True).to(device)
        t_out = clap_model.get_text_features(**t_in)
        if not isinstance(t_out, torch.Tensor):
            t_out = t_out.pooler_output
        prompt_vecs = torch.nn.functional.normalize(t_out.float(), p=2, dim=-1)

    clap_dim = int(prompt_vecs.shape[-1])
    ast_dim = int(ast_model.config.hidden_size)

    # Support resuming from partial checkpoint if present
    clap_path = cfg.out_dir / "clap_embeddings.npy"
    ast_path = cfg.out_dir / "ast_embeddings.npy"
    mask_path = cfg.out_dir / "audio_mask.npy"
    sonic_path = cfg.out_dir / "clap_sonic_scores.npy"

    if clap_path.exists() and ast_path.exists() and mask_path.exists() and sonic_path.exists():
        clap_embs = np.load(clap_path)
        ast_embs = np.load(ast_path)
        audio_mask = np.load(mask_path)
        sonic_scores = np.load(sonic_path)
        if clap_embs.shape[0] != num_songs:
            clap_embs = np.zeros((num_songs, clap_dim), dtype=np.float16)
            ast_embs = np.zeros((num_songs, ast_dim), dtype=np.float16)
            audio_mask = np.zeros(num_songs, dtype=bool)
            sonic_scores = np.zeros((num_songs, len(SONIC_PROMPTS)), dtype=np.float32)
    else:
        clap_embs = np.zeros((num_songs, clap_dim), dtype=np.float16)
        ast_embs = np.zeros((num_songs, ast_dim), dtype=np.float16)
        audio_mask = np.zeros(num_songs, dtype=bool)
        sonic_scores = np.zeros((num_songs, len(SONIC_PROMPTS)), dtype=np.float32)

    print(f"Starting streaming dual-audio extraction ({int(audio_mask.sum()):,} already cached)...", flush=True)

    # Group songs by normalized primary artist
    artist_to_songs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    artist_display: dict[str, str] = {}
    for s in songs:
        raw_art = (s.get("artists") or [s["artist"]])[0]
        na = normalize_artist_name(raw_art)
        if not na:
            continue
        artist_to_songs[na].append(s)
        if na not in artist_display:
            artist_display[na] = raw_art

    personal_artists = {
        normalize_artist_name((s.get("artists") or [s["artist"]])[0])
        for s in songs
        if s["videoId"] in personal_vids
    }
    ordered_artists = sorted(
        artist_to_songs.keys(),
        key=lambda a: (
            0 if a in personal_artists else (1 if a in bridge_artists else 2),
            -len(artist_to_songs[a]),
        ),
    )
    artist_queue_list = [
        a
        for a in ordered_artists
        if sum(1 for s in artist_to_songs[a] if not audio_mask[vid_to_idx[s["videoId"]]])
        >= (1 if a in personal_artists else 2)
    ][: cfg.max_artist_queries]

    # Queues for streaming producer -> downloader -> GPU embedder
    url_q: queue.Queue[tuple[int, str] | None] = queue.Queue(maxsize=2048)
    wav_q: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue(maxsize=512)

    enqueued_sids: set[int] = {i for i in range(num_songs) if audio_mask[i]}
    enq_lock = threading.Lock()
    stats = {"artists_done": 0, "urls_found": 0, "dl_ok": 0, "dl_fail": 0, "embedded": int(audio_mask.sum())}
    deadline = time.monotonic() + cfg.max_minutes * 60.0
    t0 = time.monotonic()
    limiter = TokenBucket(cfg.deezer_rps)

    def try_enqueue(sid: int, url: str) -> None:
        with enq_lock:
            if sid in enqueued_sids:
                return
            enqueued_sids.add(sid)
            stats["urls_found"] += 1
        url_q.put((sid, url))

    # Stage 1: Lookup workers (artist-batched Deezer -> immediate enqueue before URL token expires!)
    artist_idx_q: queue.Queue[str | None] = queue.Queue()
    for a in artist_queue_list:
        artist_idx_q.put(a)
    for _ in range(cfg.lookup_workers):
        artist_idx_q.put(None)

    def lookup_worker() -> None:
        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            while True:
                na = artist_idx_q.get()
                if na is None:
                    return
                if time.monotonic() > deadline:
                    continue
                q_name = artist_display[na]
                tracks_needed = artist_to_songs[na]
                data: list[dict[str, Any]] = []
                for attempt in range(3):
                    limiter.acquire()
                    try:
                        resp = client.get(
                            "https://api.deezer.com/search",
                            params={"q": q_name, "limit": 50},
                        ).json()
                        if isinstance(resp, dict) and resp.get("error", {}).get("code") == 4:
                            time.sleep(1.0 * (attempt + 1))
                            continue
                        data = resp.get("data", []) if isinstance(resp, dict) else []
                        break
                    except Exception:
                        time.sleep(0.4)

                dz_items: list[tuple[str, str, str]] = []
                for item in data:
                    prev = item.get("preview")
                    if not prev:
                        continue
                    da = normalize_artist_name((item.get("artist") or {}).get("name", ""))
                    dt = normalize_track_title(item.get("title", ""))
                    if dt:
                        dz_items.append((da, dt, str(prev)))

                for s in tracks_needed:
                    sid = vid_to_idx[s["videoId"]]
                    if sid in enqueued_sids:
                        continue
                    st = normalize_track_title(s["title"])
                    best_url = ""
                    best_sc = 0.0
                    for da, dt, url in dz_items:
                        art_ok = (
                            da == na
                            or na in da
                            or da in na
                            or _title_match_score(da, na) >= 0.5
                        )
                        if not art_ok:
                            continue
                        sc = _title_match_score(st, dt)
                        if sc > best_sc:
                            best_sc = sc
                            best_url = url
                    if best_sc >= 0.65 and best_url:
                        try_enqueue(sid, best_url)

                with enq_lock:
                    stats["artists_done"] += 1

    # Stage 2: Immediate MP3 download + ffmpeg 48kHz decode workers
    def download_worker() -> None:
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            while True:
                item = url_q.get()
                if item is None:
                    return
                sid, url = item
                wav: np.ndarray | None = None
                try:
                    r = client.get(url)
                    if r.status_code == 200 and len(r.content) >= 8000:
                        wav = _decode_audio_clip(r.content)
                except Exception:
                    wav = None
                if wav is not None:
                    with enq_lock:
                        stats["dl_ok"] += 1
                    wav_q.put((sid, wav))
                else:
                    with enq_lock:
                        stats["dl_fail"] += 1

    # Stage 3: Main-thread GPU batch embedder (LAION-CLAP + MIT/AST)
    def run_gpu_batch(batch: list[tuple[int, np.ndarray]]) -> None:
        sids = [x[0] for x in batch]
        wavs_48k = [x[1] for x in batch]
        # Exact 3x decimation 48kHz -> 16kHz for AST (10s = 160,000 samples)
        wavs_16k = [w[::3] for w in wavs_48k]

        clap_in = clap_proc(
            audio=wavs_48k, sampling_rate=TARGET_SR, return_tensors="pt", padding=True
        )
        clap_in = {k: v.to(device) for k, v in clap_in.items()}

        ast_in = ast_feat(wavs_16k, sampling_rate=AST_SR, return_tensors="pt")
        ast_in = {k: v.to(device) for k, v in ast_in.items()}

        use_amp = device.type == "cuda"
        with torch.no_grad():
            # Keep CLAP HTSAT in fp32 to avoid bfloat16 spectrogram precision collapse
            c_out = clap_model.get_audio_features(**clap_in)
            if not isinstance(c_out, torch.Tensor):
                c_out = c_out.pooler_output
            c_vecs = torch.nn.functional.normalize(c_out.float(), p=2, dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                a_out = ast_model(**ast_in)
                a_pool = a_out.pooler_output if a_out.pooler_output is not None else a_out.last_hidden_state.mean(dim=1)
                a_vecs = torch.nn.functional.normalize(a_pool.float(), p=2, dim=-1)

            c_f32 = c_vecs.float()
            a_f32 = a_vecs.float()
            c_scores = (c_f32 @ prompt_vecs.float().T).cpu().numpy().astype(np.float32)
            c_np = c_f32.cpu().numpy().astype(np.float16)
            a_np = a_f32.cpu().numpy().astype(np.float16)
        for k, sid in enumerate(sids):
            clap_embs[sid] = c_np[k]
            ast_embs[sid] = a_np[k]
            audio_mask[sid] = True
            sonic_scores[sid] = c_scores[k]
        stats["embedded"] += len(sids)

    # Start downloader & lookup threads
    dl_threads = [threading.Thread(target=download_worker, daemon=True) for _ in range(cfg.download_workers)]
    for t in dl_threads:
        t.start()

    lookup_threads = [threading.Thread(target=lookup_worker, daemon=True) for _ in range(cfg.lookup_workers)]
    for t in lookup_threads:
        t.start()

    # Coordinator thread: after artist lookups finish, run exact track-level fallback for Nick's remaining library,
    # then send sentinels to downloaders -> GPU loop.
    def coordinator() -> None:
        for t in lookup_threads:
            t.join()

        # Phase 2: Personal library track-level Deezer + iTunes fallback
        remaining_personal = [
            s for s in songs
            if s["videoId"] in personal_vids and vid_to_idx[s["videoId"]] not in enqueued_sids
        ][: cfg.max_personal_track_queries]
        if remaining_personal:
            print(
                f"Phase 2: Exact track-level lookup for {len(remaining_personal)} remaining personal tracks...",
                flush=True,
            )
            with httpx.Client(timeout=8.0, follow_redirects=True) as client:
                for s in remaining_personal:
                    sid = vid_to_idx[s["videoId"]]
                    q = f"{(s.get('artists') or [s['artist']])[0]} {s['title']}"
                    limiter.acquire()
                    found_url = ""
                    try:
                        r = client.get("https://api.deezer.com/search", params={"q": q, "limit": 2}).json()
                        for item in r.get("data", []) if isinstance(r, dict) else []:
                            if item.get("preview"):
                                found_url = str(item["preview"])
                                break
                    except Exception:
                        pass
                    if found_url:
                        try_enqueue(sid, found_url)

        for _ in range(cfg.download_workers):
            url_q.put(None)
        for t in dl_threads:
            t.join()
        wav_q.put(None)

    coord_thread = threading.Thread(target=coordinator, daemon=True)
    coord_thread.start()

    # Consume decoded waveforms in GPU batches on main thread
    batch: list[tuple[int, np.ndarray]] = []
    last_log = time.monotonic()
    last_ckpt = stats["embedded"]

    while True:
        item = wav_q.get()
        if item is None:
            if batch:
                run_gpu_batch(batch)
                batch.clear()
            break
        batch.append(item)
        if len(batch) >= cfg.gpu_batch_size:
            run_gpu_batch(batch)
            batch.clear()

        now = time.monotonic()
        if now - last_log >= 25.0:
            last_log = now
            print(
                f"  [{now - t0:.0f}s] artists={stats['artists_done']:,}/{len(artist_queue_list):,} | "
                f"urls={stats['urls_found']:,} | dl_ok={stats['dl_ok']:,} dl_fail={stats['dl_fail']:,} | "
                f"embedded={stats['embedded']:,} ({100*stats['embedded']/num_songs:.1f}%)",
                flush=True,
            )
        if stats["embedded"] - last_ckpt >= 4000:
            last_ckpt = stats["embedded"]
            np.save(clap_path, clap_embs)
            np.save(ast_path, ast_embs)
            np.save(mask_path, audio_mask)
            np.save(sonic_path, sonic_scores)

    coord_thread.join()

    # Final save
    np.save(clap_path, clap_embs)
    np.save(ast_path, ast_embs)
    np.save(mask_path, audio_mask)
    np.save(sonic_path, sonic_scores)

    personal_embedded = sum(1 for vid in personal_vids if vid in vid_to_idx and audio_mask[vid_to_idx[vid]])
    meta = {
        "models": [CLAP_MODEL_ID, AST_MODEL_ID],
        "clapDim": clap_dim,
        "astDim": ast_dim,
        "numSongs": num_songs,
        "embeddedSongs": int(audio_mask.sum()),
        "coveragePct": round(100.0 * float(audio_mask.mean()), 2),
        "downloadSuccessRatePct": round(
            100.0 * stats["dl_ok"] / max(stats["dl_ok"] + stats["dl_fail"], 1), 2
        ),
        "personalEmbedded": personal_embedded,
        "personalTotal": len(personal_vids),
        "elapsedSec": round(time.monotonic() - t0, 1),
        "sonicPrompts": [{"id": p[0], "name": p[1], "prompt": p[2]} for p in SONIC_PROMPTS],
    }
    (cfg.out_dir / "audio_meta_v3.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Dual-audio extraction complete: {json.dumps(meta)}", flush=True)
    return meta
