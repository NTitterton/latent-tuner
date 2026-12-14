"""Unit tests for YouTube Music auth header parsing and track normalization."""

import pytest

from latent_tuner.ytm_ingest import normalize_track, parse_headers_or_curl


def test_parse_curl_headers_and_cookie() -> None:
    curl = """curl 'https://music.youtube.com/youtubei/v1/browse?prettyPrint=false' \\
      -H 'accept: */*' \\
      -H 'x-goog-authuser: 0' \\
      -H 'x-origin: https://music.youtube.com' \\
      -b 'SAPISID=abc123; SID=xyz'"""
    parsed = parse_headers_or_curl(curl)
    assert "x-goog-authuser: 0" in parsed
    assert "cookie: SAPISID=abc123; SID=xyz" in parsed
    assert "x-origin: https://music.youtube.com" in parsed


def test_parse_raw_headers_strips_pseudo_headers() -> None:
    raw = """:authority: music.youtube.com
:method: POST
cookie:SAPISID=123
x-goog-authuser: 0
user-agent: Mozilla/5.0"""
    parsed = parse_headers_or_curl(raw)
    assert ":authority" not in parsed
    assert "cookie: SAPISID=123" in parsed
    assert "x-goog-authuser: 0" in parsed


def test_parse_empty_raises() -> None:
    with pytest.raises(ValueError):
        parse_headers_or_curl("   ")


def test_normalize_track_extracts_fields() -> None:
    item = {
        "videoId": "dQw4w9WgXcQ",
        "title": "Never Gonna Give You Up",
        "artists": [{"name": "Rick Astley", "id": "UC123"}],
        "album": {"name": "Whenever You Need Somebody"},
        "duration": "3:33",
        "year": "1987",
        "thumbnails": [
            {"url": "https://img/small.jpg", "width": 60, "height": 60},
            {"url": "https://img/large.jpg", "width": 544, "height": 544},
        ],
    }
    track = normalize_track(item)
    assert track is not None
    assert track["videoId"] == "dQw4w9WgXcQ"
    assert track["artist"] == "Rick Astley"
    assert track["album"] == "Whenever You Need Somebody"
    assert track["durationSec"] == 213
    assert track["year"] == 1987
    assert track["thumb"] == "https://img/large.jpg"


def test_normalize_track_skips_missing_video_id() -> None:
    assert normalize_track({"title": "No ID"}) is None
