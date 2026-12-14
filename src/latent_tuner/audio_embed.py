"""Audio preview resolution (Deezer/iTunes) and LAION-CLAP GPU audio embedding extraction."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

from latent_tuner.listenbrainz import normalize_track_title
from latent_tuner.public_data import normalize_artist_name

CLAP_MODEL_ID = "laion/larger_clap_music"
TARGET_SR = 48_000
CLIP_SECONDS = 10
CLIP_SAMPLES = TARGET_SR * CLIP_SECONDS

# 20 rich sonic/mood zero-shot prompts scored directly inside LAION-CLAP's shared audio-text space
SONIC_PROMPTS: list[tuple[str, str, str]] = [
    ("sonic_energetic", "High Energy & Driving", "high energy fast driving upbeat loud music track"),
    ("sonic_chill", "Chill & Relaxing", "calm mellow relaxing slow chill downtempo music"),
    ("sonic_aggressive", "Aggressive & Distorted", "aggressive heavy distorted intense chaotic loud music"),
    ("sonic_acoustic", "Warm & Acoustic", "warm acoustic guitar unplugged organic folk singer songwriter"),
    ("sonic_electronic", "Electronic & Synthesized", "electronic synthesizer drum machine digital club dance music"),
    ("sonic_breakcore", "Breakcore & Fast Breaks", "fast breakcore jungle drum and bass glitchy hyperactive breakbeats"),
    ("sonic_dreamy", "Dreamy & Ethereal", "dreamy ethereal reverb shoegaze atmospheric floating pads"),
    ("sonic_melancholic", "Dark & Melancholic", "dark sad moody melancholic emotional minor key song"),
    ("sonic_bright", "Bright & Catchy Pop", "bright cheerful happy catchy upbeat pop melody"),
    ("sonic_jazz", "Jazzy & Improvisational", "jazz saxophone upright bass brushed drums warm piano chords"),
    ("sonic_classical", "Orchestral & Piano", "classical orchestral strings solo piano cello symphony score"),
    ("sonic_rock", "Electric Guitar Rock", "electric guitar indie rock drums bass live band performance"),
    ("sonic_hiphop", "Hip-Hop Beats & Rap", "hip hop rap vocals boom bap 808 bass beat groove"),
    ("sonic_funky", "Funky & Groovy", "funky groovy bassline disco soul rhythm guitar danceable"),
    ("sonic_vocal_high", "High-Pitched / Vocaloid", "high pitched anime vocaloid hyperpop synth vocals fast pop"),
    ("sonic_instrumental", "Purely Instrumental", "purely instrumental music with no singing or vocals"),
    ("sonic_ambient", "Ambient & Drone", "minimal ambient atmospheric drone soundscape texture"),
    ("sonic_cinematic", "Epic & Cinematic", "epic dramatic cinematic movie anime video game orchestral soundtrack"),
    ("sonic_intricate", "Math Rock & Complex", "intricate math rock clean twinkly guitars odd time signature"),
    ("sonic_lofi", "Lo-Fi & Dusty", "dusty warm lofi vinyl crackle mellow study beats"),
]


class TokenBucket:
    """Thread-safe polite rate limiter."""

    def __init__(self, rate_per_sec: float) -> None:
        self.interval = 1.0 / max(rate_per_sec, 0.1)
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            if now < self.next_time:
                sleep_for = self.next_time - now
                self.next_time += self.interval
            else:
                sleep_for = 0.0
                self.next_time = now + self.interval
        if sleep_for > 0:
            time.sleep(sleep_for)


def _title_match_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.85
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _decode_audio_clip(raw_bytes: bytes) -> np.ndarray | None:
    """Decode MP3/M4A preview bytes via ffmpeg into 48 kHz mono Float32 clip."""
    for extra in (["-ss", "7", "-t", str(CLIP_SECONDS)], ["-t", str(CLIP_SECONDS)]):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                *extra,
                "-ac",
                "1",
                "-ar",
                str(TARGET_SR),
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=raw_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) >= TARGET_SR * 4 * 2:  # >= 2 seconds
            wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            if len(wav) >= CLIP_SAMPLES:
                return wav[:CLIP_SAMPLES]
            out = np.zeros(CLIP_SAMPLES, dtype=np.float32)
            out[: len(wav)] = wav
            return out
    return None


@dataclass
class AudioEmbedConfig:
    raw_dir: Path = Path("data/raw")
    public_dir: Path = Path("data/public")
    out_dir: Path = Path("artifacts/audio")
    max_artist_queries: int = 5000
    max_personal_track_queries: int = 700
    max_lookup_minutes: float = 12.0
    deezer_rps: float = 8.5
    download_workers: int = 16
    batch_size: int = 64


def resolve_preview_urls(
    songs: list[dict[str, Any]],
    personal_vids: set[str],
    bridge_artists: set[str],
    cfg: AudioEmbedConfig,
) -> dict[str, str]:
    """Resolve 30-second audio preview URLs via artist-batched Deezer search + personal fallback."""
    cache_path = cfg.out_dir / "preview_urls.json"
    preview_urls: dict[str, str] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    print(f"Loaded {len(preview_urls):,} cached preview URLs.", flush=True)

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

    # Priority order: personal artists first, then ListenBrainz bridge artists, then largest catalog artists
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

    # Filter out artists whose tracks are already mostly resolved
    artist_queue = [
        a
        for a in ordered_artists
        if sum(1 for s in artist_to_songs[a] if s["videoId"] not in preview_urls) >= (1 if a in personal_artists else 2)
    ][: cfg.max_artist_queries]

    limiter = TokenBucket(cfg.deezer_rps)
    lock = threading.Lock()
    deadline = time.monotonic() + cfg.max_lookup_minutes * 60.0
    matched_count = 0

    def query_deezer_artist(na: str) -> int:
        if time.monotonic() > deadline:
            return 0
        q_name = artist_display[na]
        tracks_needed = artist_to_songs[na]
        data: list[dict[str, Any]] = []
        for attempt in range(3):
            limiter.acquire()
            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.get(
                        "https://api.deezer.com/search",
                        params={"q": q_name, "limit": 50},
                    ).json()
                if isinstance(resp, dict) and resp.get("error", {}).get("code") == 4:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                data = resp.get("data", []) if isinstance(resp, dict) else []
                break
            except Exception:
                time.sleep(0.5)

        if not data:
            return 0

        # Index returned Deezer tracks with preview URLs
        dz_items: list[tuple[str, str, str]] = []
        for item in data:
            prev = item.get("preview")
            if not prev:
                continue
            da = normalize_artist_name((item.get("artist") or {}).get("name", ""))
            dt = normalize_track_title(item.get("title", ""))
            if dt:
                dz_items.append((da, dt, str(prev)))

        hits = 0
        new_matches: dict[str, str] = {}
        for s in tracks_needed:
            vid = s["videoId"]
            if vid in preview_urls:
                continue
            st = normalize_track_title(s["title"])
            best_url = ""
            best_sc = 0.0
            for da, dt, url in dz_items:
                # Require artist similarity so unrelated covers/same-title songs don't cross-match
                art_ok = (da == na) or (na in da) or (da in na) or (_title_match_score(da, na) >= 0.5)
                if not art_ok:
                    continue
                sc = _title_match_score(st, dt)
                if sc > best_sc:
                    best_sc = sc
                    best_url = url
            if best_sc >= 0.65 and best_url:
                new_matches[vid] = best_url
                hits += 1

        if new_matches:
            with lock:
                preview_urls.update(new_matches)
        return hits

    print(
        f"Phase 1: Artist-batched Deezer lookup for {len(artist_queue):,} artists "
        f"(budget {cfg.max_lookup_minutes:.1f} min)...",
        flush=True,
    )
    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(query_deezer_artist, a) for a in artist_queue]
        for fut in as_completed(futs):
            matched_count += fut.result()
            done += 1
            if done % 400 == 0 or done == len(futs):
                print(
                    f"  artists {done:,}/{len(futs):,} | matched previews={len(preview_urls):,}",
                    flush=True,
                )

    # Phase 2: Exact track-level lookup for Nick's still-unmatched personal tracks
    unmatched_personal = [
        s
        for s in songs
        if s["videoId"] in personal_vids and s["videoId"] not in preview_urls
    ][: cfg.max_personal_track_queries]

    if unmatched_personal and time.monotonic() < deadline + 120:
        print(
            f"Phase 2: Track-level lookup for {len(unmatched_personal):,} remaining personal tracks...",
            flush=True,
        )

        def query_single_track(s: dict[str, Any]) -> bool:
            q = f"{(s.get('artists') or [s['artist']])[0]} {s['title']}"
            limiter.acquire()
            try:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.get(
                        "https://api.deezer.com/search", params={"q": q, "limit": 3}
                    ).json()
                    for item in resp.get("data", []) if isinstance(resp, dict) else []:
                        if item.get("preview"):
                            with lock:
                                preview_urls[s["videoId"]] = str(item["preview"])
                            return True
            except Exception:
                pass
            return False

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(query_single_track, unmatched_personal))

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(preview_urls), encoding="utf-8")
    print(f"Resolved {len(preview_urls):,} total preview URLs.", flush=True)
    return preview_urls


def extract_clap_embeddings(cfg: AudioEmbedConfig) -> dict[str, Any]:
    """Download previews, decode 48kHz clips, and extract 512-D LAION-CLAP embeddings on GPU."""
    from transformers import ClapModel, ClapProcessor

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ytm_cat = json.loads((cfg.raw_dir / "ytm_catalog.json").read_text(encoding="utf-8"))
    user_lib = json.loads((cfg.raw_dir / "user_library.json").read_text(encoding="utf-8"))
    lb_path = cfg.public_dir / "listenbrainz_2026.json"
    lb_data = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.exists() else {}

    songs: list[dict[str, Any]] = ytm_cat["songs"]
    vid_to_idx = {s["videoId"]: i for i, s in enumerate(songs)}
    num_songs = len(songs)

    personal_vids: set[str] = set()
    for t in user_lib.get("liked", []) + user_lib.get("history", []) + user_lib.get("library", []):
        personal_vids.add(t["videoId"])
    for pl in user_lib.get("playlists", []):
        personal_vids.update(pl.get("videoIds", []))

    bridge_artists = {b["artistNorm"] for b in lb_data.get("personalBridgeArtists", [])}
    preview_urls = resolve_preview_urls(songs, personal_vids, bridge_artists, cfg)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Loading {CLAP_MODEL_ID} on {device}...", flush=True)
    processor = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
    model = ClapModel.from_pretrained(CLAP_MODEL_ID).to(device)
    model.eval()

    # Pre-encode the 20 sonic/mood text prompts in CLAP's shared audio-text space
    prompt_texts = [p[2] for p in SONIC_PROMPTS]
    with torch.no_grad():
        t_inputs = processor(text=prompt_texts, return_tensors="pt", padding=True).to(device)
        t_out = model.get_text_features(**t_inputs)
        if not isinstance(t_out, torch.Tensor):
            t_out = t_out.pooler_output
        prompt_vecs = torch.nn.functional.normalize(t_out.float(), p=2, dim=-1)  # [P, 512]

    clap_dim = int(prompt_vecs.shape[-1])
    clap_embs = np.zeros((num_songs, clap_dim), dtype=np.float16)
    clap_mask = np.zeros(num_songs, dtype=bool)
    sonic_scores = np.zeros((num_songs, len(SONIC_PROMPTS)), dtype=np.float32)

    # Stream download + ffmpeg decode in chunks, then run GPU CLAP batches
    items = [(vid_to_idx[vid], url) for vid, url in preview_urls.items() if vid in vid_to_idx]
    print(
        f"Downloading & embedding {len(items):,} audio previews with LAION-CLAP on {device}...",
        flush=True,
    )

    def fetch_and_decode(pair: tuple[int, str]) -> tuple[int, np.ndarray | None]:
        sid, url = pair
        try:
            with httpx.Client(timeout=12.0, follow_redirects=True) as client:
                r = client.get(url)
                if r.status_code != 200 or len(r.content) < 8000:
                    return sid, None
            wav = _decode_audio_clip(r.content)
            return sid, wav
        except Exception:
            return sid, None

    chunk_size = 512
    embedded_total = 0
    failed_total = 0
    t0 = time.monotonic()

    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        decoded: list[tuple[int, np.ndarray]] = []
        with ThreadPoolExecutor(max_workers=cfg.download_workers) as pool:
            for sid, wav in pool.map(fetch_and_decode, chunk):
                if wav is not None:
                    decoded.append((sid, wav))
                else:
                    failed_total += 1

        # GPU inference in batches
        for b_start in range(0, len(decoded), cfg.batch_size):
            batch = decoded[b_start : b_start + cfg.batch_size]
            sids = [x[0] for x in batch]
            wavs = [x[1] for x in batch]
            inputs = processor(
                audio=wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        a_out = model.get_audio_features(**inputs)
                else:
                    a_out = model.get_audio_features(**inputs)
                if not isinstance(a_out, torch.Tensor):
                    a_out = a_out.pooler_output
                a_vecs = torch.nn.functional.normalize(a_out.float(), p=2, dim=-1)
                scores = (a_vecs @ prompt_vecs.T).cpu().numpy().astype(np.float32)
                vecs_np = a_vecs.cpu().numpy().astype(np.float16)

            for k, sid in enumerate(sids):
                clap_embs[sid] = vecs_np[k]
                clap_mask[sid] = True
                sonic_scores[sid] = scores[k]
            embedded_total += len(sids)

        elapsed = time.monotonic() - t0
        print(
            f"  chunk {min(start + chunk_size, len(items)):,}/{len(items):,} | "
            f"embedded={embedded_total:,} failed={failed_total:,} ({elapsed:.0f}s)",
            flush=True,
        )

    personal_embedded = sum(1 for vid in personal_vids if vid in vid_to_idx and clap_mask[vid_to_idx[vid]])

    np.save(cfg.out_dir / "clap_embeddings.npy", clap_embs)
    np.save(cfg.out_dir / "clap_mask.npy", clap_mask)
    np.save(cfg.out_dir / "clap_sonic_scores.npy", sonic_scores)
    meta = {
        "model": CLAP_MODEL_ID,
        "clapDim": clap_dim,
        "numSongs": num_songs,
        "embeddedSongs": int(clap_mask.sum()),
        "coveragePct": round(100.0 * float(clap_mask.mean()), 2),
        "personalEmbedded": personal_embedded,
        "personalTotal": len(personal_vids),
        "sonicPrompts": [{"id": p[0], "name": p[1], "prompt": p[2]} for p in SONIC_PROMPTS],
    }
    (cfg.out_dir / "audio_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
