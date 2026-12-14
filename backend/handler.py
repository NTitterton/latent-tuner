"""Serverless AWS Lambda HTTP API for Latent Tuner user state (DynamoDB-backed)."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
import uuid
from decimal import Decimal
from typing import Any

USER_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")
DEFAULT_USER_ID = "nick"
MAX_VECTOR_DIM = 512
MAX_PLAYLIST_SONGS = 1000
MAX_PLAYLIST_NAME = 120
MAX_BOOKMARK_NAME = 120


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return int(obj) if obj % 1 == 0 else float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _to_ddb(val: Any) -> Any:
    if isinstance(val, float):
        return Decimal(str(round(val, 6)))
    if isinstance(val, list):
        return [_to_ddb(x) for x in val]
    if isinstance(val, dict):
        return {k: _to_ddb(v) for k, v in val.items()}
    return val


def _from_ddb(val: Any) -> Any:
    if isinstance(val, Decimal):
        return int(val) if val % 1 == 0 else float(val)
    if isinstance(val, list):
        return [_from_ddb(x) for x in val]
    if isinstance(val, dict):
        return {k: _from_ddb(v) for k, v in val.items()}
    return val


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {
            "content-type": "application/json",
            "cache-control": "no-store",
        },
        "body": json.dumps(body, default=_json_default),
    }


def _parse_body(event: dict[str, Any]) -> dict[str, Any]:
    raw = event.get("body")
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    if event.get("isBase64Encoded") and isinstance(raw, str):
        try:
            raw = base64.b64decode(raw).decode("utf-8")
        except Exception as exc:
            raise ValueError("Invalid base64 body") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON body") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


def _finite_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) and abs(f) <= 1e4 else default


def _get_user_id(event: dict[str, Any]) -> str:
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    uid = str(headers.get("x-user-id") or DEFAULT_USER_ID).strip()
    if not USER_ID_RE.match(uid):
        raise ValueError("Invalid X-User-Id header")
    return uid


def _validate_vector(vec: Any) -> list[float]:
    if not isinstance(vec, list) or not (2 <= len(vec) <= MAX_VECTOR_DIM):
        raise ValueError("vector must be a list of floats")
    out: list[float] = []
    for x in vec:
        if not isinstance(x, (int, float)):
            raise ValueError("vector entries must be numeric")
        fx = float(x)
        if fx != fx or abs(fx) > 1e4:
            raise ValueError("vector contains non-finite value")
        out.append(round(fx, 6))
    return out


class StateStore:
    """Thin DynamoDB wrapper (mockable in tests)."""

    def __init__(self, table: Any) -> None:
        self.table = table

    def query_user(self, user_id: str) -> list[dict[str, Any]]:
        pk = f"USER#{user_id}"
        items: list[dict[str, Any]] = []
        try:
            from boto3.dynamodb.conditions import Key

            kce: Any = Key("pk").eq(pk)
        except ImportError:
            kce = pk
        kwargs: dict[str, Any] = {"KeyConditionExpression": kce}
        while True:
            resp = self.table.query(**kwargs)
            items.extend(resp.get("Items", []))
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            kwargs["ExclusiveStartKey"] = last_key
        return [_from_ddb(it) for it in items]

    def put_item(self, item: dict[str, Any]) -> None:
        self.table.put_item(Item=_to_ddb(item))

    def delete_item(self, pk: str, sk: str) -> None:
        self.table.delete_item(Key={"pk": pk, "sk": sk})


def handle_request(event: dict[str, Any], store: StateStore) -> dict[str, Any]:
    """Route Lambda Function URL / HTTP API v2 event."""
    rc = event.get("requestContext") or {}
    http_info = rc.get("http") or {}
    method = str(http_info.get("method") or event.get("httpMethod") or "GET").upper()
    path = str(event.get("rawPath") or http_info.get("path") or event.get("path") or "/").rstrip("/")
    if not path:
        path = "/"

    if method == "OPTIONS":
        return _response(200, {"ok": True})

    if method == "GET" and path == "/api/health":
        return _response(200, {"ok": True, "service": "latent-tuner-api", "ts": int(time.time())})

    try:
        user_id = _get_user_id(event)
    except ValueError as exc:
        return _response(400, {"error": str(exc)})

    pk = f"USER#{user_id}"
    now = int(time.time())

    try:
        if method == "GET" and path == "/api/state":
            items = store.query_user(user_id)
            likes: list[str] = []
            dislikes: list[str] = []
            unliked: list[str] = []
            playlists: list[dict[str, Any]] = []
            bookmarks: list[dict[str, Any]] = []
            cursor_state: dict[str, Any] | None = None

            for it in items:
                sk = str(it.get("sk", ""))
                if sk == "STATE":
                    cursor_state = {
                        "activeVector": it.get("activeVector"),
                        "liveGravity": bool(it.get("liveGravity", False)),
                        "discoverOnly": bool(it.get("discoverOnly", False)),
                        "discoverMode": it.get("discoverMode"),
                        "statusLabel": it.get("statusLabel"),
                        "updatedAt": it.get("updatedAt"),
                    }
                elif sk.startswith("FEEDBACK#"):
                    vid = str(it.get("videoId") or sk.split("#", 1)[1])
                    status = it.get("status")
                    if status == "like":
                        likes.append(vid)
                    elif status == "dislike":
                        dislikes.append(vid)
                    elif status == "unliked":
                        unliked.append(vid)
                elif sk.startswith("PLAYLIST#"):
                    playlists.append(
                        {
                            "id": it.get("id") or sk.split("#", 1)[1],
                            "name": it.get("name", "Untitled"),
                            "description": it.get("description", ""),
                            "videoIds": it.get("videoIds", []),
                            "source": it.get("source", "custom"),
                            "createdAt": it.get("createdAt", 0),
                            "updatedAt": it.get("updatedAt", 0),
                        }
                    )
                elif sk.startswith("BOOKMARK#"):
                    bookmarks.append(
                        {
                            "id": it.get("id") or sk.split("#", 1)[1],
                            "name": it.get("name", "Bookmark"),
                            "note": it.get("note", ""),
                            "vector": it.get("vector", []),
                            "x": it.get("x", 0.0),
                            "y": it.get("y", 0.0),
                            "createdAt": it.get("createdAt", 0),
                        }
                    )

            playlists.sort(key=lambda p: p.get("updatedAt", 0), reverse=True)
            bookmarks.sort(key=lambda b: b.get("createdAt", 0), reverse=True)
            return _response(
                200,
                {
                    "userId": user_id,
                    "likes": sorted(set(likes)),
                    "dislikes": sorted(set(dislikes)),
                    "unliked": sorted(set(unliked)),
                    "playlists": playlists,
                    "bookmarks": bookmarks,
                    "cursor": cursor_state,
                },
            )

        if method == "PUT" and path == "/api/state/cursor":
            body = _parse_body(event)
            dmode = body.get("discoverMode")
            if dmode not in ("new_artists", "new_songs", "all"):
                dmode = "new_artists" if body.get("discoverOnly", True) else "all"
            item: dict[str, Any] = {
                "pk": pk,
                "sk": "STATE",
                "liveGravity": bool(body.get("liveGravity", False)),
                "discoverOnly": dmode != "all",
                "discoverMode": dmode,
                "statusLabel": str(body.get("statusLabel") or "").strip()[:140],
                "updatedAt": now,
            }
            if body.get("activeVector") is not None:
                item["activeVector"] = _validate_vector(body["activeVector"])
            store.put_item(item)
            return _response(200, {"ok": True, "updatedAt": now})

        if method == "PUT" and path.startswith("/api/feedback/"):
            video_id = path.split("/api/feedback/", 1)[1].strip()
            if not video_id or len(video_id) > 64 or "/" in video_id:
                return _response(400, {"error": "Invalid videoId"})
            body = _parse_body(event)
            status = str(body.get("status", "")).lower()
            sk = f"FEEDBACK#{video_id}"
            if status == "none":
                store.delete_item(pk, sk)
                return _response(200, {"ok": True, "videoId": video_id, "status": "none"})
            if status not in ("like", "dislike", "unliked"):
                return _response(400, {"error": "status must be 'like', 'dislike', 'unliked', or 'none'"})
            store.put_item(
                {
                    "pk": pk,
                    "sk": sk,
                    "videoId": video_id,
                    "status": status,
                    "updatedAt": now,
                }
            )
            return _response(200, {"ok": True, "videoId": video_id, "status": status})

        if method == "POST" and path == "/api/playlists":
            body = _parse_body(event)
            name = str(body.get("name") or "").strip()[:MAX_PLAYLIST_NAME]
            if not name:
                return _response(400, {"error": "Playlist name is required"})
            desc = str(body.get("description") or "").strip()[:400]
            raw_vids = body.get("videoIds") or []
            if not isinstance(raw_vids, list):
                return _response(400, {"error": "videoIds must be a list"})
            vids = list(dict.fromkeys(str(v) for v in raw_vids[:MAX_PLAYLIST_SONGS] if isinstance(v, str)))
            pl_id = str(body.get("id") or f"pl_{uuid.uuid4().hex[:10]}")
            if not USER_ID_RE.match(pl_id):
                return _response(400, {"error": "Invalid playlist id"})
            pl_item = {
                "pk": pk,
                "sk": f"PLAYLIST#{pl_id}",
                "id": pl_id,
                "name": name,
                "description": desc,
                "videoIds": vids,
                "source": "custom",
                "createdAt": now,
                "updatedAt": now,
            }
            store.put_item(pl_item)
            return _response(201, {"playlist": {k: v for k, v in pl_item.items() if k not in ("pk", "sk")}})

        if method == "PUT" and path.startswith("/api/playlists/"):
            pl_id = path.split("/api/playlists/", 1)[1].strip()
            if not USER_ID_RE.match(pl_id):
                return _response(400, {"error": "Invalid playlist id"})
            body = _parse_body(event)
            name = str(body.get("name") or "").strip()[:MAX_PLAYLIST_NAME]
            if not name:
                return _response(400, {"error": "Playlist name is required"})
            desc = str(body.get("description") or "").strip()[:400]
            raw_vids = body.get("videoIds") or []
            if not isinstance(raw_vids, list):
                return _response(400, {"error": "videoIds must be a list"})
            vids = list(dict.fromkeys(str(v) for v in raw_vids[:MAX_PLAYLIST_SONGS] if isinstance(v, str)))
            pl_item = {
                "pk": pk,
                "sk": f"PLAYLIST#{pl_id}",
                "id": pl_id,
                "name": name,
                "description": desc,
                "videoIds": vids,
                "source": str(body.get("source") or "custom"),
                "createdAt": int(body.get("createdAt") or now),
                "updatedAt": now,
            }
            store.put_item(pl_item)
            return _response(200, {"playlist": {k: v for k, v in pl_item.items() if k not in ("pk", "sk")}})

        if method == "DELETE" and path.startswith("/api/playlists/"):
            pl_id = path.split("/api/playlists/", 1)[1].strip()
            if not USER_ID_RE.match(pl_id):
                return _response(400, {"error": "Invalid playlist id"})
            store.delete_item(pk, f"PLAYLIST#{pl_id}")
            return _response(200, {"ok": True, "deleted": pl_id})

        if method == "POST" and path == "/api/bookmarks":
            body = _parse_body(event)
            name = str(body.get("name") or "").strip()[:MAX_BOOKMARK_NAME]
            if not name:
                return _response(400, {"error": "Bookmark name is required"})
            vec = _validate_vector(body.get("vector"))
            bm_id = f"bm_{uuid.uuid4().hex[:10]}"
            bm_item = {
                "pk": pk,
                "sk": f"BOOKMARK#{bm_id}",
                "id": bm_id,
                "name": name,
                "note": str(body.get("note") or "").strip()[:300],
                "vector": vec,
                "x": _finite_float(body.get("x", 0.0)),
                "y": _finite_float(body.get("y", 0.0)),
                "createdAt": now,
            }
            store.put_item(bm_item)
            return _response(201, {"bookmark": {k: v for k, v in bm_item.items() if k not in ("pk", "sk")}})

        if method == "DELETE" and path.startswith("/api/bookmarks/"):
            bm_id = path.split("/api/bookmarks/", 1)[1].strip()
            if not USER_ID_RE.match(bm_id):
                return _response(400, {"error": "Invalid bookmark id"})
            store.delete_item(pk, f"BOOKMARK#{bm_id}")
            return _response(200, {"ok": True, "deleted": bm_id})

        return _response(404, {"error": f"Not found: {method} {path}"})
    except ValueError as exc:
        return _response(400, {"error": str(exc)})


_STORE: StateStore | None = None


def _get_store() -> StateStore:
    global _STORE
    if _STORE is None:
        import boto3

        table_name = os.environ["TABLE_NAME"]
        ddb = boto3.resource("dynamodb")
        _STORE = StateStore(ddb.Table(table_name))
    return _STORE


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    return handle_request(event, _get_store())
