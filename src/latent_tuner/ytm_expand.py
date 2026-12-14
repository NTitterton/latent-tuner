"""Concurrent expansion of the YouTube Music playable catalog & community playlist graph."""

from __future__ import annotations

import json
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm
from ytmusicapi import YTMusic

from latent_tuner.public_data import normalize_artist_name
from latent_tuner.ytm_ingest import DEFAULT_AUTH_PATH, RAW_DIR, normalize_track

# Broad modern + classic subgenre / mood community playlist queries
EXPANDED_GENRE_QUERIES: list[tuple[str, str]] = [
    ("vocaloid_utau", "kasane teto vocaloid songs"),
    ("vocaloid_utau", "inabakumori kikuo vocaloid"),
    ("vocaloid_utau", "synthv utau bangers"),
    ("breakcore_dnb", "femtanyl machine girl breakcore"),
    ("breakcore_dnb", "atmospheric jungle liquid dnb"),
    ("breakcore_dnb", "digital hardcore cybergrind"),
    ("hyperpop_glitch", "hyperpop dariacore glitchcore"),
    ("hyperpop_glitch", "kawaii future bass snail's house"),
    ("indie_rock", "hippo campus good kid indie rock"),
    ("indie_rock", "bedroom pop indie surf rock"),
    ("indie_rock", "indie pop upbeat melodic"),
    ("indie_rock", "garage rock revival 2000s"),
    ("alternative", "alt rock melancholic anthems"),
    ("alternative", "art rock experimental indie"),
    ("shoegaze_dream", "nu gaze dream pop shoegaze"),
    ("shoegaze_dream", "ethereal wave slowcore"),
    ("math_rock", "japanese math rock midwest emo"),
    ("math_rock", "instrumental prog math rock"),
    ("post_rock", "cinematic post rock instrumental"),
    ("electronic", "idm braindance aphex twin boards of canada"),
    ("electronic", "uk garage 2step future garage"),
    ("electronic", "french house nu disco daft punk"),
    ("electronic", "electroclash synthpop darkwave"),
    ("house_techno", "minimal techno melodic house"),
    ("house_techno", "acid house detroit techno"),
    ("synthwave", "darksynth retrowave cyberpunk"),
    ("ambient", "ambient electronic drone sleep"),
    ("ambient", "modern classical ambient piano"),
    ("lofi_chill", "nujabes chillhop instrumental beats"),
    ("soundtrack_vgm", "anime ost hiroyuki sawano kensuke ushio"),
    ("soundtrack_vgm", "video game ost indie games soundtrack"),
    ("soundtrack_vgm", "silent hill persona nier soundtrack"),
    ("kpop_jpop", "japanese indie rock jrock anime"),
    ("kpop_jpop", "shibuya kei city pop 80s japan"),
    ("kpop_jpop", "kpop r&b alt kpop"),
    ("hip_hop", "abstract hip hop experimental rap"),
    ("hip_hop", "jazz rap 90s east coast hip hop"),
    ("hip_hop", "cloud rap alternative hip hop"),
    ("rnb_soul", "alternative r&b psychedelic soul"),
    ("rnb_soul", "motown 70s classic soul"),
    ("funk_disco", "japanese jazz fusion casiopea funk"),
    ("funk_disco", "p-funk boogie disco grooves"),
    ("jazz", "spiritual jazz hard bop modal"),
    ("jazz", "modern jazz fusion nu jazz"),
    ("bossa_latin", "mpb tropicalia brazilian bossa"),
    ("bossa_latin", "salsa cumbia latin psychedelic"),
    ("classical", "impressionist piano debussy ravel"),
    ("classical", "baroque bach vivaldi string quartet"),
    ("folk_acoustic", "chamber folk freak folk acoustic"),
    ("folk_acoustic", "celtic traditional acoustic folk"),
    ("country_americana", "outlaw country folk americana"),
    ("classic_rock", "psychedelic rock 60s 70s progressive"),
    ("metal", "post metal atmospheric blackgaze"),
    ("metal", "djent progressive metalcore"),
    ("punk", "post punk coldwave goth rock"),
    ("punk", "skate punk melodic hardcore"),
    ("pop", "art pop avant pop synth"),
    ("afrobeat_world", "ethio jazz desert blues afrobeat"),
    ("blues", "delta blues chicago electric blues"),
]


@dataclass
class ExpandConfig:
    auth_path: Path = DEFAULT_AUTH_PATH
    raw_dir: Path = RAW_DIR
    public_dir: Path = Path("data/public")
    personal_artist_queries: int = 65
    playlists_per_artist: int = 3
    bridge_artist_limit: int = 180
    playlists_per_genre: int = 5
    max_tracks_per_playlist: int = 50
    workers: int = 5
    sleep_sec: float = 0.08


def expand_ytm_catalog(cfg: ExpandConfig) -> dict[str, Any]:
    """Expand existing ytm_catalog.json with personal-artist playlists, LB bridge artists, and global playlists."""
    cat_path = cfg.raw_dir / "ytm_catalog.json"
    lib_path = cfg.raw_dir / "user_library.json"
    lb_path = cfg.public_dir / "listenbrainz_2026.json"

    if not cat_path.exists() or not lib_path.exists():
        raise FileNotFoundError("Run `latent-tuner ingest-ytm` first.")

    ytm_cat = json.loads(cat_path.read_text(encoding="utf-8"))
    user_lib = json.loads(lib_path.read_text(encoding="utf-8"))
    lb_data = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.exists() else {}

    catalog: dict[str, dict[str, Any]] = {s["videoId"]: dict(s) for s in ytm_cat.get("songs", [])}
    song_tags: dict[str, set[str]] = defaultdict(set)
    for vid, s in catalog.items():
        for t in s.get("seedTags") or []:
            song_tags[vid].add(t)

    co_sessions: list[dict[str, Any]] = list(ytm_cat.get("sessions", []))
    community_playlists: list[dict[str, Any]] = list(ytm_cat.get("communityPlaylists", []))
    seen_pl_ids: set[str] = {p["id"] for p in community_playlists} | {
        p["id"] for p in user_lib.get("playlists", [])
    }
    seen_session_sources: set[str] = {str(s.get("source", "")) for s in co_sessions}

    initial_songs = len(catalog)
    initial_playlists = len(community_playlists)
    lock = threading.Lock()
    tls = threading.local()

    def get_client() -> YTMusic:
        if not hasattr(tls, "ytm"):
            tls.ytm = YTMusic(str(cfg.auth_path)) if cfg.auth_path.exists() else YTMusic()
        return tls.ytm

    def upsert_locked(track: dict[str, Any], tag: str | None = None) -> None:
        vid = track["videoId"]
        if vid not in catalog:
            catalog[vid] = dict(track)
        else:
            existing = catalog[vid]
            if not existing.get("album") and track.get("album"):
                existing["album"] = track["album"]
            if not existing.get("year") and track.get("year"):
                existing["year"] = track["year"]
            if not existing.get("thumb") and track.get("thumb"):
                existing["thumb"] = track["thumb"]
            if not existing.get("durationSec") and track.get("durationSec"):
                existing["durationSec"] = track["durationSec"]
        if tag:
            song_tags[vid].add(tag)

    # Collect Nick's top personal artists
    ac: Counter[str] = Counter()
    for t in user_lib.get("liked", []) + user_lib.get("history", []) + user_lib.get("library", []):
        for a in t.get("artists", []):
            ac[a] += 2
    for pl in user_lib.get("playlists", []):
        for vid in pl.get("videoIds", []):
            if vid in catalog:
                for a in catalog[vid].get("artists", []):
                    ac[a] += 1
    top_personal_artists = [a for a, _ in ac.most_common(cfg.personal_artist_queries)]

    # Build community playlist search jobs: (tag_or_None, query, limit_playlists, source_prefix)
    pl_jobs: list[tuple[str | None, str, int, str]] = []
    for artist in top_personal_artists:
        pl_jobs.append((None, f"{artist} playlist", cfg.playlists_per_artist, "personal_bridge_pl"))
    for genre, query in EXPANDED_GENRE_QUERIES:
        pl_jobs.append((genre, query, cfg.playlists_per_genre, "genre_pl"))

    def run_playlist_job(job: tuple[str | None, str, int, str]) -> int:
        tag, query, limit_pls, prefix = job
        ytm = get_client()
        added = 0
        try:
            hits = ytm.search(query, filter="community_playlists", limit=limit_pls + 4) or []
        except Exception:
            return 0

        for hit in hits:
            if added >= limit_pls:
                break
            browse_id = hit.get("browseId") or hit.get("playlistId")
            if not browse_id or not isinstance(browse_id, str):
                continue
            pl_id = browse_id[2:] if browse_id.startswith("VL") else browse_id
            with lock:
                if pl_id in seen_pl_ids:
                    continue
                seen_pl_ids.add(pl_id)
            try:
                pl_full = ytm.get_playlist(pl_id, limit=cfg.max_tracks_per_playlist)
            except Exception:
                continue
            tracks: list[dict[str, Any]] = []
            vids: list[str] = []
            seen_local: set[str] = set()
            for item in pl_full.get("tracks", []):
                nt = normalize_track(item)
                if nt is not None and nt["videoId"] not in seen_local:
                    seen_local.add(nt["videoId"])
                    tracks.append(nt)
                    vids.append(nt["videoId"])
            if len(vids) >= 6:
                with lock:
                    for nt in tracks:
                        upsert_locked(nt, tag=tag)
                    community_playlists.append(
                        {
                            "id": pl_id,
                            "title": str(pl_full.get("title") or hit.get("title") or query),
                            "genre": tag or "bridge",
                            "videoIds": vids,
                        }
                    )
                    src = f"{prefix}:{tag or 'bridge'}:{pl_id}"
                    if src not in seen_session_sources:
                        seen_session_sources.add(src)
                        co_sessions.append({"source": src, "genre": tag or "bridge", "videoIds": vids})
                added += 1
            time.sleep(cfg.sleep_sec * random.uniform(0.6, 1.3))
        return added

    print(
        f"1/2 Fetching community playlists across {len(top_personal_artists)} personal artists "
        f"+ {len(EXPANDED_GENRE_QUERIES)} subgenre queries ({cfg.workers} workers)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futs = [pool.submit(run_playlist_job, j) for j in pl_jobs]
        for _ in tqdm(as_completed(futs), total=len(futs), desc="Expanded playlists"):
            pass

    # 2/2 Seed ListenBrainz 2026 personal bridge artists directly into playable YouTube Music catalog!
    bridges = lb_data.get("personalBridgeArtists", [])[: cfg.bridge_artist_limit]
    existing_artists_norm = {
        normalize_artist_name(a)
        for s in catalog.values()
        for a in (s.get("artists") or [s["artist"]])
    }
    bridge_targets = [
        b["displayName"]
        for b in bridges
        if b.get("artistNorm") not in existing_artists_norm
    ]
    # Also seed top 60 bridges even if 1 song exists, so each bridge artist has solid coverage + radio edges
    for b in bridges[:60]:
        if b["displayName"] not in bridge_targets:
            bridge_targets.append(b["displayName"])

    def run_bridge_artist(artist_name: str) -> int:
        ytm = get_client()
        try:
            hits = ytm.search(artist_name, filter="songs", limit=5) or []
        except Exception:
            return 0
        tracks = [nt for h in hits if (nt := normalize_track(h)) is not None]
        if not tracks:
            return 0
        seed_vid = tracks[0]["videoId"]
        session_vids = [t["videoId"] for t in tracks]
        try:
            watch = ytm.get_watch_playlist(videoId=seed_vid, limit=18)
            for item in watch.get("tracks", []):
                nt = normalize_track(item)
                if nt is not None:
                    tracks.append(nt)
                    if nt["videoId"] not in session_vids:
                        session_vids.append(nt["videoId"])
        except Exception:
            pass
        with lock:
            for nt in tracks:
                upsert_locked(nt)
            src = f"radio_lb_bridge:{normalize_artist_name(artist_name)}:{seed_vid}"
            if len(session_vids) >= 2 and src not in seen_session_sources:
                seen_session_sources.add(src)
                co_sessions.append({"source": src, "videoIds": session_vids})
        time.sleep(cfg.sleep_sec * random.uniform(0.6, 1.3))
        return len(tracks)

    if bridge_targets:
        print(
            f"2/2 Seeding {len(bridge_targets)} ListenBrainz 2026 bridge artists into playable YT Music catalog...",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            futs = [pool.submit(run_bridge_artist, a) for a in bridge_targets]
            for _ in tqdm(as_completed(futs), total=len(futs), desc="LB bridge artists"):
                pass

    songs_out: list[dict[str, Any]] = []
    for vid, track in catalog.items():
        tc = dict(track)
        tc["seedTags"] = sorted(song_tags.get(vid, set()))
        songs_out.append(tc)

    ytm_cat["songs"] = songs_out
    ytm_cat["sessions"] = co_sessions
    ytm_cat["communityPlaylists"] = community_playlists
    ytm_cat["stats"] = {
        **(ytm_cat.get("stats") or {}),
        "totalSongs": len(songs_out),
        "communityPlaylistCount": len(community_playlists),
        "sessionCount": len(co_sessions),
    }

    # Atomic replace
    tmp = cat_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ytm_cat), encoding="utf-8")
    tmp.rename(cat_path)

    return {
        "initialSongs": initial_songs,
        "finalSongs": len(songs_out),
        "addedSongs": len(songs_out) - initial_songs,
        "initialCommunityPlaylists": initial_playlists,
        "finalCommunityPlaylists": len(community_playlists),
        "addedCommunityPlaylists": len(community_playlists) - initial_playlists,
        "totalSessions": len(co_sessions),
        "bridgeArtistsSeeded": len(bridge_targets),
    }
