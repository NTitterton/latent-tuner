"""YouTube Music authentication and personal + catalog graph ingestion."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm
from ytmusicapi import YTMusic
from ytmusicapi import setup as ytm_setup

DEFAULT_AUTH_PATH = Path(".local/browser.json")
RAW_DIR = Path("data/raw")

# Curated broad multi-genre discovery queries so the latent hypersphere covers
# diverse musical neighborhoods far beyond a single listener's library.
GENRE_ANCHOR_QUERIES: dict[str, list[str]] = {
    "electronic": ["Daft Punk Around the World", "Aphex Twin Windowlicker", "Four Tet Lush", "Floating Points"],
    "synthwave": ["Kavinsky Nightcall", "The Midnight Sunset", "Com Truise Brokendate"],
    "ambient": ["Brian Eno An Ending Ascent", "Stars of the Lid", "Tim Hecker Virgins", "Nils Frahm Says"],
    "indie_rock": ["Radiohead Reckoner", "Tame Impala Let It Happen", "Alvvays Archie Marry Me", "Interpol Obstacle 1"],
    "alternative": ["Pixies Where Is My Mind", "LCD Soundsystem All My Friends", "Gorillaz Feel Good Inc"],
    "classic_rock": ["Pink Floyd Time", "Fleetwood Mac Dreams", "Led Zeppelin Stairway to Heaven", "David Bowie Heroes"],
    "metal": ["Tool Lateralus", "Metallica Master of Puppets", "Deftones Be Quiet and Drive", "Gojira Stranded"],
    "punk": ["The Clash London Calling", "Fugazi Waiting Room", "IDLES Danny Nedelko"],
    "hip_hop": ["Kendrick Lamar Money Trees", "MF DOOM Rapp Snitch Knishes", "A Tribe Called Quest Electric Relaxation", "J Dilla Donuts"],
    "rnb_soul": ["Frank Ocean Nights", "D'Angelo Untitled", "Erykah Badu Didn't Cha Know", "SZA Good Days"],
    "funk_disco": ["Stevie Wonder Superstition", "Parliament Flash Light", "Chic Le Freak", "Vulfpeck Dean Town"],
    "jazz": ["Miles Davis So What", "John Coltrane Naima", "Bill Evans Peace Piece", "Kamasi Washington Truth", "Robert Glasper"],
    "bossa_latin": ["Stan Getz Joao Gilberto The Girl From Ipanema", "Bad Bunny Tití Me Preguntó", "Buena Vista Social Club Chan Chan"],
    "classical": ["Claude Debussy Clair de Lune", "Max Richter On The Nature of Daylight", "Bach Cello Suite No 1", "Rachmaninoff Piano Concerto 2"],
    "folk_acoustic": ["Nick Drake Pink Moon", "Fleet Foxes Helplessness Blues", "Elliott Smith Between the Bars", "Bon Iver Holocene"],
    "country_americana": ["Johnny Cash Hurt", "Chris Stapleton Tennessee Whiskey", "Kacey Musgraves Slow Burn", "Sturgill Simpson Turtles All The Way Down"],
    "pop": ["Carly Rae Jepsen Run Away With Me", "Dua Lipa Levitating", "Billie Eilish Birds of a Feather", "Charli XCX 360"],
    "shoegaze_dream": ["My Bloody Valentine When You Sleep", "Slowdive Alison", "Cocteau Twins Heaven or Las Vegas", "Beach House Space Song"],
    "post_rock": ["Explosions in the Sky Your Hand in Mine", "Sigur Ros Svefn-g-englar", "Godspeed You Black Emperor Storm"],
    "afrobeat_world": ["Fela Kuti Zombie", "Khruangbin Time You and I", "Tinariwen Sastanàqqàm", "Nujabes Feather"],
    "soundtrack_vgm": ["Joe Hisaishi One Summer's Day", "C418 Sweden", "Christopher Larkin Greenpath", "Hans Zimmer Time", "Lena Raine Resurrections"],
    "blues": ["B.B. King The Thrill Is Gone", "Stevie Ray Vaughan Texas Flood", "Muddy Waters Mannish Boy"],
    "kpop_jpop": ["NewJeans Ditto", "Tatsuro Yamashita Ride On Time", "Lamp For Lovers", "Hikaru Utada First Love"],
    "vocaloid_utau": ["Kasane Teto Override", "Hatsune Miku World is Mine", "inabakumori Lagtrain", "Kikuo Love Me Love Me Love Me", "DECO*27 Rabbit Hole"],
    "hyperpop_glitch": ["100 gecs money machine", "SOPHIE Immaterial", "underscores Locals", "glaive astrid"],
    "breakcore_dnb": ["Sewerslvt Pretty Cvnt", "Machine Girl Ghost", "Pendulum Tarantula", "LTJ Bukem Atlantis"],
    "house_techno": ["Fred again.. Delilah", "Disclosure Latch", "Bicep Glue", "Peggy Gou It Goes Like Nanana"],
    "math_rock": ["toe Goodbye", "American Football Never Meant", "Polyphia Playing God", "chon Bubble Dream"],
    "lofi_chill": ["Nujabes Aruarian Dance", "Jinsang Affection", "Idealism Controlla"],
}

COMMUNITY_PLAYLIST_QUERIES: list[tuple[str, str]] = [
    ("vocaloid_utau", "vocaloid kasane teto playlist"),
    ("hyperpop_glitch", "hyperpop glitchcore playlist"),
    ("breakcore_dnb", "breakcore jungle dnb playlist"),
    ("electronic", "electronic idm dance essentials"),
    ("house_techno", "deep house melodic techno"),
    ("synthwave", "synthwave outrun night drive"),
    ("ambient", "ambient focus atmospheric music"),
    ("indie_rock", "indie rock classics modern"),
    ("alternative", "alternative rock 90s 2000s"),
    ("classic_rock", "classic rock 70s essentials"),
    ("metal", "progressive metal heavy riffs"),
    ("punk", "post punk indie punk"),
    ("hip_hop", "hip hop boom bap lyrical"),
    ("rnb_soul", "neo soul alternative r&b"),
    ("funk_disco", "funk disco groove classics"),
    ("jazz", "modal jazz cool jazz late night"),
    ("bossa_latin", "bossa nova brazilian jazz"),
    ("classical", "classical piano cello masterpieces"),
    ("folk_acoustic", "indie folk acoustic mellow"),
    ("country_americana", "alt country americana roots"),
    ("pop", "synth pop dance pop hits"),
    ("shoegaze_dream", "shoegaze dream pop ethereal"),
    ("post_rock", "post rock instrumental cinematic"),
    ("math_rock", "math rock midwest emo"),
    ("afrobeat_world", "afrobeat psychedelic global groove"),
    ("soundtrack_vgm", "video game soundtrack anime ost"),
    ("blues", "electric blues soul blues"),
    ("kpop_jpop", "japanese city pop shibuya kei"),
    ("lofi_chill", "lofi hip hop chill beats"),
]


def parse_headers_or_curl(raw_text: str) -> str:
    """Accept either raw HTTP request headers OR a Chrome 'Copy as cURL' command.

    Returns normalized 'Header-Name: value' lines suitable for ytmusicapi.setup().
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Input headers text is empty.")

    # Detect 'Copy as cURL'
    if text.startswith("curl ") or "\ncurl " in text:
        # Join shell line continuations
        joined = re.sub(r"\\\r?\n", " ", text)
        tokens = shlex.split(joined)
        headers: list[str] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in ("-H", "--header") and i + 1 < len(tokens):
                hdr = tokens[i + 1].strip()
                if ":" in hdr and not hdr.startswith(":"):
                    k, v = hdr.split(":", 1)
                    headers.append(f"{k.strip()}: {v.strip()}")
                i += 2
            elif tok in ("-b", "--cookie") and i + 1 < len(tokens):
                headers.append(f"cookie: {tokens[i + 1].strip()}")
                i += 2
            else:
                i += 1
        if not headers:
            raise ValueError("Could not extract any -H / -b headers from cURL command.")
        return "\n".join(headers)

    # Otherwise pass through raw request headers (normalize 'Key:Val' -> 'Key: Val',
    # while keeping Chrome's separate-line key/value format intact for ytmusicapi).
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith((":", "POST ", "GET ", "OPTIONS ", "HTTP/")):
            continue
        if ":" in stripped and not stripped.endswith(":"):
            k, v = stripped.split(":", 1)
            lines.append(f"{k.strip()}: {v.strip()}")
        else:
            lines.append(stripped)
    if not lines:
        raise ValueError("No valid request headers found in input.")
    return "\n".join(lines)


def setup_browser_auth(
    output_path: Path = DEFAULT_AUTH_PATH,
    raw_headers: str | None = None,
    from_file: Path | None = None,
    from_clipboard: bool = False,
) -> dict[str, Any]:
    """Create ytmusicapi browser.json and verify authenticated access."""
    if from_clipboard:
        raw_headers = subprocess.check_output(["pbpaste"], text=True)
    elif from_file is not None:
        raw_headers = from_file.read_text(encoding="utf-8")
    elif raw_headers is None:
        print(
            "Paste request headers (or 'Copy as cURL') from an authenticated music.youtube.com\n"
            "POST request (e.g. 'browse') in DevTools Network tab, then press Ctrl-D:\n"
        )
        raw_headers = sys.stdin.read()

    normalized = parse_headers_or_curl(raw_headers)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ytm_setup(filepath=str(output_path), headers_raw=normalized)

    # Quick smoke verification
    ytm = YTMusic(str(output_path))
    liked = ytm.get_liked_songs(limit=5)
    tracks = liked.get("tracks", []) if isinstance(liked, dict) else []
    playlists = ytm.get_library_playlists(limit=10)
    return {
        "auth_path": str(output_path),
        "sample_liked_count": len(tracks),
        "sample_liked_titles": [t.get("title") for t in tracks[:3]],
        "sample_playlist_count": len(playlists) if isinstance(playlists, list) else 0,
    }


def _parse_duration_seconds(item: dict[str, Any]) -> int:
    if isinstance(item.get("duration_seconds"), (int, float)):
        return int(item["duration_seconds"])
    length = item.get("length") or item.get("duration") or ""
    if not isinstance(length, str) or ":" not in length:
        return 0
    parts = length.split(":")
    try:
        vals = [int(p) for p in parts]
    except ValueError:
        return 0
    if len(vals) == 2:
        return vals[0] * 60 + vals[1]
    if len(vals) == 3:
        return vals[0] * 3600 + vals[1] * 60 + vals[2]
    return 0


def _pick_thumbnail(item: dict[str, Any]) -> str:
    thumbs = item.get("thumbnails") or item.get("thumbnail") or []
    if isinstance(thumbs, dict):
        thumbs = thumbs.get("thumbnails", [])
    if not isinstance(thumbs, list) or not thumbs:
        return ""
    # Pick medium/high res thumbnail (around 226-544px)
    best = sorted(thumbs, key=lambda t: int(t.get("width", 0) or 0))
    return str(best[-1].get("url", ""))


def normalize_track(item: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a ytmusicapi track object into a canonical dictionary."""
    video_id = item.get("videoId")
    if not video_id or not isinstance(video_id, str):
        return None
    title = (item.get("title") or "").strip()
    if not title:
        return None

    artists_raw = item.get("artists") or []
    artists: list[str] = []
    if isinstance(artists_raw, list):
        for a in artists_raw:
            if isinstance(a, dict) and a.get("name"):
                name = str(a["name"]).strip()
                if name and name not in artists:
                    artists.append(name)
            elif isinstance(a, str) and a.strip() and a.strip() not in artists:
                artists.append(a.strip())
    artist_str = ", ".join(artists) if artists else "Unknown Artist"

    album_raw = item.get("album")
    album = ""
    if isinstance(album_raw, dict):
        album = str(album_raw.get("name") or "").strip()
    elif isinstance(album_raw, str):
        album = album_raw.strip()

    year = item.get("year")
    year_int: int | None = None
    if isinstance(year, int):
        year_int = year
    elif isinstance(year, str) and year.isdigit():
        year_int = int(year)

    return {
        "videoId": video_id,
        "title": title,
        "artist": artist_str,
        "artists": artists or [artist_str],
        "album": album,
        "durationSec": _parse_duration_seconds(item),
        "year": year_int,
        "thumb": _pick_thumbnail(item),
        "likeStatus": item.get("likeStatus"),
    }


@dataclass
class IngestConfig:
    auth_path: Path = DEFAULT_AUTH_PATH
    output_dir: Path = RAW_DIR
    user_radio_seeds: int = 75
    radio_limit: int = 25
    genre_radio_limit: int = 20
    playlists_per_genre: int = 4
    max_tracks_per_community_playlist: int = 50
    sleep_sec: float = 0.12


def ingest_youtube_music(cfg: IngestConfig) -> dict[str, Any]:
    """Download Nick's YouTube Music library and expand a playable song radio graph."""
    if not cfg.auth_path.exists():
        raise FileNotFoundError(
            f"YouTube Music auth file not found at {cfg.auth_path}. "
            "Run `uv run latent-tuner auth` first."
        )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ytm = YTMusic(str(cfg.auth_path))

    print("1/5 Fetching liked songs...")
    liked_resp = ytm.get_liked_songs(limit=5000)
    liked_tracks = [
        t for item in (liked_resp.get("tracks", []) if isinstance(liked_resp, dict) else [])
        if (t := normalize_track(item)) is not None
    ]

    print("2/5 Fetching listening history...")
    try:
        history_raw = ytm.get_history()
    except Exception as exc:
        print(f"  Warning: get_history failed ({exc}), continuing.")
        history_raw = []
    history_tracks = [
        t for item in (history_raw if isinstance(history_raw, list) else [])
        if (t := normalize_track(item)) is not None
    ]

    print("3/5 Fetching library songs & playlists...")
    try:
        lib_raw = ytm.get_library_songs(limit=3000)
    except Exception as exc:
        print(f"  Warning: get_library_songs failed ({exc}), continuing.")
        lib_raw = []
    library_tracks = [
        t for item in (lib_raw if isinstance(lib_raw, list) else [])
        if (t := normalize_track(item)) is not None
    ]

    playlists_meta = ytm.get_library_playlists(limit=100) or []
    playlists: list[dict[str, Any]] = []
    for pl in tqdm(playlists_meta, desc="Playlists"):
        pl_id = pl.get("playlistId")
        if not pl_id or pl_id == "LM":
            continue
        try:
            pl_full = ytm.get_playlist(pl_id, limit=1000)
        except Exception:
            continue
        tracks = [
            t for item in pl_full.get("tracks", [])
            if (t := normalize_track(item)) is not None
        ]
        if tracks:
            playlists.append(
                {
                    "id": str(pl_id),
                    "name": str(pl_full.get("title") or pl.get("title") or "Untitled"),
                    "description": str(pl_full.get("description") or ""),
                    "videoIds": [t["videoId"] for t in tracks],
                    "tracks": tracks,
                }
            )
        time.sleep(cfg.sleep_sec * 0.5)

    try:
        subs_raw = ytm.get_library_subscriptions(limit=500) or []
        subscribed_artists = [
            str(a.get("artist") or a.get("title") or "").strip()
            for a in subs_raw
            if (a.get("artist") or a.get("title"))
        ]
    except Exception:
        subscribed_artists = []

    user_library = {
        "liked": liked_tracks,
        "history": history_tracks,
        "library": library_tracks,
        "playlists": [
            {
                "id": p["id"],
                "name": p["name"],
                "description": p["description"],
                "videoIds": p["videoIds"],
            }
            for p in playlists
        ],
        "subscribedArtists": subscribed_artists,
    }
    (cfg.output_dir / "user_library.json").write_text(
        json.dumps(user_library, indent=2), encoding="utf-8"
    )

    # Merge all known tracks into master catalog
    catalog: dict[str, dict[str, Any]] = {}
    song_tags: dict[str, set[str]] = defaultdict(set)
    co_sessions: list[dict[str, Any]] = []

    def upsert(track: dict[str, Any], tag: str | None = None) -> None:
        vid = track["videoId"]
        if vid not in catalog:
            catalog[vid] = dict(track)
        else:
            # Prefer richer metadata (album, year, thumb, duration)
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

    for t in liked_tracks:
        upsert(t)
    for t in history_tracks:
        upsert(t)
    for t in library_tracks:
        upsert(t)
    for p in playlists:
        for t in p["tracks"]:
            upsert(t)
        if len(p["videoIds"]) >= 2:
            co_sessions.append({"source": f"playlist:{p['id']}", "videoIds": p["videoIds"]})

    # 4/5 Expand radio neighborhoods around a diverse sample of Nick's library
    print("4/5 Expanding YouTube Music radio graph around your library...")
    user_seed_pool: list[str] = []
    seen_artists: set[str] = set()
    # First pick one song per distinct artist across liked + history + library for max breadth
    for t in liked_tracks + history_tracks + library_tracks:
        primary_artist = t["artists"][0].lower()
        if primary_artist not in seen_artists:
            seen_artists.add(primary_artist)
            user_seed_pool.append(t["videoId"])
        if len(user_seed_pool) >= cfg.user_radio_seeds:
            break
    # Top up if fewer unique artists than user_radio_seeds
    if len(user_seed_pool) < cfg.user_radio_seeds:
        seen_vids = set(user_seed_pool)
        for t in liked_tracks + history_tracks + library_tracks:
            if t["videoId"] not in seen_vids:
                seen_vids.add(t["videoId"])
                user_seed_pool.append(t["videoId"])
            if len(user_seed_pool) >= cfg.user_radio_seeds:
                break

    for vid in tqdm(user_seed_pool, desc="Personal radio"):
        try:
            watch = ytm.get_watch_playlist(videoId=vid, limit=cfg.radio_limit)
            session_vids = [vid]
            for item in watch.get("tracks", []):
                nt = normalize_track(item)
                if nt is not None:
                    upsert(nt)
                    if nt["videoId"] != vid:
                        session_vids.append(nt["videoId"])
            if len(session_vids) >= 2:
                co_sessions.append({"source": f"radio_user:{vid}", "videoIds": session_vids})
        except Exception:
            pass
        time.sleep(cfg.sleep_sec)

    # 5/6 Expand global multi-genre anchor neighborhoods so teleportation works everywhere
    print("5/6 Expanding multi-genre global anchors...")
    anchor_queries = [
        (genre, query)
        for genre, queries in GENRE_ANCHOR_QUERIES.items()
        for query in queries
    ]
    for genre, query in tqdm(anchor_queries, desc="Genre anchors"):
        try:
            results = ytm.search(query, filter="songs", limit=2)
            if not results:
                continue
            seed_track = normalize_track(results[0])
            if seed_track is None:
                continue
            upsert(seed_track, tag=genre)
            vid = seed_track["videoId"]
            watch = ytm.get_watch_playlist(videoId=vid, limit=cfg.genre_radio_limit)
            session_vids = [vid]
            for item in watch.get("tracks", []):
                nt = normalize_track(item)
                if nt is not None:
                    upsert(nt, tag=genre)
                    if nt["videoId"] != vid:
                        session_vids.append(nt["videoId"])
            if len(session_vids) >= 2:
                co_sessions.append(
                    {"source": f"radio_genre:{genre}:{vid}", "genre": genre, "videoIds": session_vids}
                )
        except Exception:
            pass
        time.sleep(cfg.sleep_sec)

    # 6/6 Fetch diverse community playlists as real-curator multi-user taste profiles
    print("6/6 Fetching diverse community playlists for multi-user collaborative signals...")
    community_playlists: list[dict[str, Any]] = []
    seen_pl_ids: set[str] = {p["id"] for p in playlists}
    for genre, query in tqdm(COMMUNITY_PLAYLIST_QUERIES, desc="Community playlists"):
        try:
            pl_results = ytm.search(query, filter="community_playlists", limit=cfg.playlists_per_genre + 2)
        except Exception:
            continue
        added = 0
        for pl_hit in pl_results or []:
            if added >= cfg.playlists_per_genre:
                break
            browse_id = pl_hit.get("browseId") or pl_hit.get("playlistId")
            if not browse_id or not isinstance(browse_id, str):
                continue
            pl_id = browse_id[2:] if browse_id.startswith("VL") else browse_id
            if pl_id in seen_pl_ids:
                continue
            seen_pl_ids.add(pl_id)
            try:
                pl_full = ytm.get_playlist(pl_id, limit=cfg.max_tracks_per_community_playlist)
            except Exception:
                continue
            vids: list[str] = []
            for item in pl_full.get("tracks", []):
                nt = normalize_track(item)
                if nt is not None:
                    upsert(nt, tag=genre)
                    if nt["videoId"] not in vids:
                        vids.append(nt["videoId"])
            if len(vids) >= 6:
                community_playlists.append(
                    {
                        "id": pl_id,
                        "title": str(pl_full.get("title") or pl_hit.get("title") or query),
                        "genre": genre,
                        "videoIds": vids,
                    }
                )
                co_sessions.append(
                    {"source": f"community_playlist:{genre}:{pl_id}", "genre": genre, "videoIds": vids}
                )
                added += 1
            time.sleep(cfg.sleep_sec * 0.6)

    # Attach collected seed tags
    songs_out: list[dict[str, Any]] = []
    for vid, track in catalog.items():
        track_copy = dict(track)
        track_copy["seedTags"] = sorted(song_tags.get(vid, set()))
        songs_out.append(track_copy)

    catalog_payload = {
        "songs": songs_out,
        "sessions": co_sessions,
        "communityPlaylists": community_playlists,
        "stats": {
            "totalSongs": len(songs_out),
            "likedCount": len(liked_tracks),
            "historyCount": len(history_tracks),
            "libraryCount": len(library_tracks),
            "playlistCount": len(playlists),
            "communityPlaylistCount": len(community_playlists),
            "sessionCount": len(co_sessions),
        },
    }
    (cfg.output_dir / "ytm_catalog.json").write_text(
        json.dumps(catalog_payload, indent=2), encoding="utf-8"
    )
    return catalog_payload["stats"]
