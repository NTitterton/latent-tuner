"""Streaming downloader & parser for modern 2026 ListenBrainz public listen dumps."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from latent_tuner.public_data import normalize_artist_name

LB_INCREMENTAL_INDEX = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/incremental/"


def normalize_track_title(title: str) -> str:
    """Canonical lowercase alphanumeric track title for cross-dataset matching."""
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", text)
    text = re.sub(r"\s*feat\.?.*$", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def discover_recent_dumps(num_days: int = 3) -> list[tuple[str, str]]:
    """Find the most recent full-sized (>50MB) ListenBrainz incremental listen dump URLs."""
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        idx_html = client.get(LB_INCREMENTAL_INDEX).text
        dirs = re.findall(r'href="(listenbrainz-dump-\d+-\d+-\d+-incremental/)"', idx_html)
        dirs = sorted(set(dirs), reverse=True)

        found: list[tuple[str, str]] = []
        for d in dirs:
            if len(found) >= num_days:
                break
            dir_url = LB_INCREMENTAL_INDEX + d
            sub_html = client.get(dir_url).text
            # Match listens tar.zst and check size column (e.g. "410M" or "477M", skip tiny "2855" empties)
            m = re.search(
                r'href="(listenbrainz-listens-dump-[^"]+\.tar\.zst)"[^<]*</a>\s+\S+\s+\S+\s+(\d+(?:\.\d+)?)([KMG]?)',
                sub_html,
            )
            if not m:
                continue
            fname, size_num, unit = m.group(1), float(m.group(2)), m.group(3)
            size_mb = (
                size_num * 1024
                if unit == "G"
                else size_num
                if unit == "M"
                else size_num / 1024
                if unit == "K"
                else size_num / (1024 * 1024)
            )
            if size_mb < 50.0:
                continue
            found.append((fname, dir_url + fname))
        return found


def download_file(url: str, dest: Path) -> Path:
    """Stream-download a large dump file to disk if not already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"  Using cached {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  Downloading {url}...", flush=True)
    with httpx.Client(follow_redirects=True, timeout=600.0) as client, client.stream("GET", url) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        written = 0
        next_report = 50_000_000
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
                written += len(chunk)
                if written >= next_report:
                    pct = f" ({100 * written / total:.0f}%)" if total else ""
                    print(f"    {written / 1e6:.0f} MB{pct}...", flush=True)
                    next_report += 100_000_000
    tmp.rename(dest)
    print(f"  Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def stream_parse_listenbrainz_tar_zst(
    archive_paths: list[Path],
    max_users: int = 25_000,
    min_user_artists: int = 5,
    max_listens_per_archive: int | None = None,
) -> dict[str, Any]:
    """Stream-parse one or more ListenBrainz .tar.zst listen dumps using zstd."""
    user_artists: dict[str, Counter[str]] = defaultdict(Counter)
    user_tracks: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    artist_display_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_listens = 0
    total_files = 0

    for archive in archive_paths:
        print(f"  Streaming {archive.name}...", flush=True)
        proc = subprocess.Popen(
            ["zstd", "-dc", str(archive)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        archive_listens = 0
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.endswith(".listens"):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    total_files += 1
                    for raw_line in fobj:
                        if not raw_line or raw_line[0] != 123:  # '{'
                            continue
                        try:
                            rec = json.loads(raw_line)
                        except json.JSONDecodeError:
                            continue
                        uid = rec.get("user_id") or rec.get("user_name")
                        tm = rec.get("track_metadata")
                        if not uid or not isinstance(tm, dict):
                            continue
                        artist_raw = tm.get("artist_name")
                        track_raw = tm.get("track_name")
                        if not isinstance(artist_raw, str) or not artist_raw.strip():
                            continue
                        anorm = normalize_artist_name(artist_raw)
                        if not anorm or len(anorm) < 2:
                            continue

                        ukey = str(uid)
                        user_artists[ukey][anorm] += 1
                        if len(artist_display_counts[anorm]) < 4 or artist_raw in artist_display_counts[anorm]:
                            artist_display_counts[anorm][artist_raw.strip()] += 1
                        if isinstance(track_raw, str) and track_raw.strip():
                            tnorm = normalize_track_title(track_raw)
                            if tnorm:
                                user_tracks[ukey][(anorm, tnorm)] += 1

                        total_listens += 1
                        archive_listens += 1
                        if archive_listens % 1_000_000 == 0:
                            print(
                                f"    parsed {archive_listens / 1e6:.1f}M listens "
                                f"({len(user_artists):,} users)...",
                                flush=True,
                            )
                        if max_listens_per_archive and archive_listens >= max_listens_per_archive:
                            break
                    if max_listens_per_archive and archive_listens >= max_listens_per_archive:
                        break
        finally:
            proc.terminate()
            proc.wait()

    print(
        f"  Finished streaming: {total_listens:,} total listens across {len(user_artists):,} raw users.",
        flush=True,
    )

    # Filter active users with diverse taste (>= min_user_artists distinct artists)
    eligible = [
        (uid, ac)
        for uid, ac in user_artists.items()
        if len(ac) >= min_user_artists
    ]
    eligible.sort(key=lambda kv: (-len(kv[1]), -sum(kv[1].values())))
    eligible = eligible[:max_users]

    # Compute global artist user-document frequencies among selected users
    artist_user_df: Counter[str] = Counter()
    for _uid, ac in eligible:
        for a in ac:
            artist_user_df[a] += 1

    # Retain artists heard by >= 2 users
    valid_artists = {a for a, df in artist_user_df.items() if df >= 2}
    artist_display = {
        a: artist_display_counts[a].most_common(1)[0][0]
        for a in valid_artists
        if artist_display_counts.get(a)
    }

    users_out: list[dict[str, Any]] = []
    for uid, ac in eligible:
        top_a = [(a, c) for a, c in ac.most_common(80) if a in valid_artists]
        if len(top_a) < min_user_artists:
            continue
        tc = user_tracks.get(uid)
        top_t = (
            [
                {"a": a, "t": t, "w": int(c)}
                for (a, t), c in tc.most_common(60)
                if a in valid_artists
            ]
            if tc
            else []
        )
        users_out.append(
            {
                "userId": f"lb_{uid}",
                "artists": [{"artist": a, "weight": int(c)} for a, c in top_a],
                "tracks": top_t,
            }
        )

    return {
        "source": "listenbrainz-2026-incremental",
        "archives": [p.name for p in archive_paths],
        "artistDisplay": artist_display,
        "artistUserDf": {a: int(artist_user_df[a]) for a in valid_artists},
        "users": users_out,
        "stats": {
            "totalListensParsed": total_listens,
            "totalListenFiles": total_files,
            "rawUserCount": len(user_artists),
            "retainedUserCount": len(users_out),
            "retainedArtistCount": len(valid_artists),
        },
    }


def compute_personal_bridge_artists(
    lb_data: dict[str, Any],
    personal_artists: set[str],
    top_k: int = 250,
    min_co_users: int = 3,
) -> list[dict[str, Any]]:
    """Find brand-new artists most co-listened with personal_artists by 2026 ListenBrainz users."""
    artist_df: dict[str, int] = lb_data.get("artistUserDf", {})
    artist_display: dict[str, str] = lb_data.get("artistDisplay", {})
    users: list[dict[str, Any]] = lb_data.get("users", [])

    matched_users = 0
    cand_score: Counter[str] = Counter()
    cand_users: Counter[str] = Counter()
    cand_shared_with: dict[str, Counter[str]] = defaultdict(Counter)

    for u in users:
        u_artists = {e["artist"]: float(e["weight"]) for e in u.get("artists", [])}
        overlap = [a for a in u_artists if a in personal_artists]
        if not overlap:
            continue
        matched_users += 1
        # Weight users by rare/niche overlap with personal tastes (sum of 1/sqrt(df_overlap))
        overlap_rarity = sum(1.0 / math.sqrt(artist_df.get(a, 1) + 4.0) for a in overlap)
        user_affinity = min(overlap_rarity, 3.0) / math.sqrt(max(len(u_artists), 1))
        for cand, w in u_artists.items():
            if cand in personal_artists:
                continue
            df = artist_df.get(cand, 1)
            # Strong PMI/IDF damping so niche co-listened artists beat generic mainstream pop
            idf = 1.0 / math.pow(df + 8.0, 0.80)
            cand_score[cand] += user_affinity * math.log1p(w) * idf
            cand_users[cand] += 1
            for src in overlap[:4]:
                cand_shared_with[cand][src] += 1

    bridges: list[dict[str, Any]] = []
    for cand, score in cand_score.most_common():
        if cand_users[cand] < min_co_users:
            continue
        bridges.append(
            {
                "artistNorm": cand,
                "displayName": artist_display.get(cand, cand),
                "score": round(float(score), 4),
                "coUsers": int(cand_users[cand]),
                "globalUsers": int(artist_df.get(cand, 0)),
                "bridgedFrom": [
                    artist_display.get(a, a) for a, _ in cand_shared_with[cand].most_common(3)
                ],
            }
        )
        if len(bridges) >= top_k:
            break

    print(
        f"  Matched {matched_users:,} real 2026 ListenBrainz users to your personal artists; "
        f"discovered {len(bridges)} high-affinity bridge artists.",
        flush=True,
    )
    return bridges


def ingest_listenbrainz(
    out_dir: Path = Path("data/public"),
    raw_dir: Path = Path("data/raw"),
    num_days: int = 3,
    max_users: int = 25_000,
    out_filename: str = "listenbrainz_2026.json",
) -> dict[str, Any]:
    """Download and parse recent 2026 ListenBrainz dumps + compute personal bridge artists."""
    lb_dir = out_dir / "listenbrainz"
    lb_dir.mkdir(parents=True, exist_ok=True)

    print(f"Discovering latest {num_days} ListenBrainz 2026 dumps...", flush=True)
    dumps = discover_recent_dumps(num_days=num_days)
    if not dumps:
        raise RuntimeError("No ListenBrainz incremental dumps found.")

    archive_paths: list[Path] = []
    for fname, url in dumps:
        archive_paths.append(download_file(url, lb_dir / fname))

    parsed = stream_parse_listenbrainz_tar_zst(archive_paths, max_users=max_users)

    # Compute personal bridge artists if user_library.json exists
    user_lib_path = raw_dir / "user_library.json"
    ytm_cat_path = raw_dir / "ytm_catalog.json"
    personal_artists: set[str] = set()
    if user_lib_path.exists():
        ul = json.loads(user_lib_path.read_text(encoding="utf-8"))
        vmap: dict[str, dict[str, Any]] = {}
        if ytm_cat_path.exists():
            cat = json.loads(ytm_cat_path.read_text(encoding="utf-8"))
            vmap = {s["videoId"]: s for s in cat.get("songs", [])}
        for t in ul.get("liked", []) + ul.get("history", []) + ul.get("library", []):
            for a in t.get("artists", []):
                na = normalize_artist_name(a)
                if na:
                    personal_artists.add(na)
        for pl in ul.get("playlists", []):
            for vid in pl.get("videoIds", []):
                if vid in vmap:
                    for a in vmap[vid].get("artists", []):
                        na = normalize_artist_name(a)
                        if na:
                            personal_artists.add(na)

    bridges = (
        compute_personal_bridge_artists(parsed, personal_artists, top_k=250)
        if personal_artists
        else []
    )
    parsed["personalBridgeArtists"] = bridges

    out_path = out_dir / out_filename
    out_path.write_text(json.dumps(parsed), encoding="utf-8")

    stats = dict(parsed["stats"])
    stats["personalArtistsMatchedInLB"] = sum(
        1 for a in personal_artists if a in parsed["artistUserDf"]
    )
    stats["personalArtistsTotal"] = len(personal_artists)
    stats["bridgeArtistsDiscovered"] = len(bridges)
    stats["topBridgeExamples"] = [b["displayName"] for b in bridges[:15]]
    return stats
