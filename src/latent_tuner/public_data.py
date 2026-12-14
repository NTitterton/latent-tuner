"""Public multi-user listening & tag dataset ingestion (HetRec 2011 Last.fm 2K)."""

from __future__ import annotations

import io
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

LASTFM_2K_URL = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"


def normalize_artist_name(name: str) -> str:
    """Canonical lowercase alphanumeric artist key for cross-dataset matching."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = re.sub(r"\s*\([^)]*\)", "", text)
    text = re.sub(r"^the\s+", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def _clean_tag(tag: str) -> str:
    t = tag.strip().lower()
    t = re.sub(r"[^a-z0-9\-\s&]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_hetrec_lastfm_zip(
    zip_bytes: bytes,
    max_users: int = 2000,
    top_tags_per_artist: int = 12,
    min_tag_count: int = 10,
) -> dict[str, Any]:
    """Parse HetRec 2011 Last.fm 2K zip into normalized multi-user & artist-tag structures."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        artists_raw = zf.read("artists.dat").decode("latin-1")
        tags_raw = zf.read("tags.dat").decode("latin-1")
        user_artists_raw = zf.read("user_artists.dat").decode("latin-1")
        user_tagged_raw = zf.read("user_taggedartists.dat").decode("latin-1")

    artist_id_to_norm: dict[str, str] = {}
    artist_id_to_name: dict[str, str] = {}
    for line in artists_raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        aid, name = parts[0].strip(), parts[1].strip()
        norm = normalize_artist_name(name)
        if norm:
            artist_id_to_norm[aid] = norm
            artist_id_to_name[aid] = name

    tag_id_to_text: dict[str, str] = {}
    for line in tags_raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        tid, val = parts[0].strip(), _clean_tag(parts[1])
        if val and len(val) >= 2 and len(val) <= 32:
            tag_id_to_text[tid] = val

    # Count global tag frequency to filter noisy personal tags (e.g. "seen live", "my fav")
    blocked_tags = {
        "seen live",
        "favorites",
        "favourite",
        "favourites",
        "favorite",
        "awesome",
        "love",
        "loved",
        "good",
        "great",
        "best",
        "albums i own",
        "spotify",
        "my music",
        "check out",
    }
    global_tag_counts: Counter[str] = Counter()
    artist_tag_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for line in user_tagged_raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        aid, tid = parts[1].strip(), parts[2].strip()
        norm = artist_id_to_norm.get(aid)
        tval = tag_id_to_text.get(tid)
        if norm and tval and tval not in blocked_tags:
            global_tag_counts[tval] += 1
            artist_tag_counts[norm][tval] += 1

    valid_tags = {t for t, c in global_tag_counts.items() if c >= min_tag_count}
    artist_tags: dict[str, list[str]] = {}
    for norm, counter in artist_tag_counts.items():
        filtered = [(t, c) for t, c in counter.most_common() if t in valid_tags]
        if filtered:
            artist_tags[norm] = [t for t, _ in filtered[:top_tags_per_artist]]

    # Parse user -> [(artist_norm, weight)]
    user_listens: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for line in user_artists_raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        uid, aid, weight_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
        norm = artist_id_to_norm.get(aid)
        if not norm:
            continue
        try:
            w = int(weight_str)
        except ValueError:
            continue
        if w > 0:
            user_listens[uid].append((norm, w))

    users_out: list[dict[str, Any]] = []
    for uid, pairs in sorted(user_listens.items(), key=lambda kv: -len(kv[1]))[:max_users]:
        if len(pairs) < 5:
            continue
        # Aggregate weights per normalized artist name
        agg: Counter[str] = Counter()
        for norm, w in pairs:
            agg[norm] += w
        users_out.append(
            {
                "userId": f"lfm_{uid}",
                "artists": [{"artist": a, "weight": int(w)} for a, w in agg.most_common(60)],
            }
        )

    return {
        "source": "hetrec2011-lastfm-2k",
        "url": LASTFM_2K_URL,
        "artistTags": artist_tags,
        "users": users_out,
        "stats": {
            "userCount": len(users_out),
            "taggedArtistCount": len(artist_tags),
            "uniqueValidTags": len(valid_tags),
        },
    }


def ingest_public_dataset(
    out_dir: Path = Path("data/public"),
    max_users: int = 2000,
) -> dict[str, Any]:
    """Download and parse HetRec Last.fm 2K multi-user & tag dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "hetrec2011-lastfm-2k.zip"

    if not zip_path.exists():
        print(f"Downloading {LASTFM_2K_URL}...")
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(LASTFM_2K_URL)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
    else:
        print(f"Using cached {zip_path}")

    parsed = parse_hetrec_lastfm_zip(zip_path.read_bytes(), max_users=max_users)
    out_json = out_dir / "lastfm_2k.json"
    out_json.write_text(json.dumps(parsed), encoding="utf-8")
    return parsed["stats"]
