"""Unit tests for the serverless DynamoDB-backed Lambda API."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Allow importing backend/handler.py directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import handler  # noqa: E402


class FakeDynamoTable:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    def put_item(self, Item: dict[str, Any]) -> None:  # noqa: N803
        self.rows[(Item["pk"], Item["sk"])] = dict(Item)

    def delete_item(self, Key: dict[str, str]) -> None:  # noqa: N803
        self.rows.pop((Key["pk"], Key["sk"]), None)

    def query(self, **_kwargs: Any) -> dict[str, Any]:
        expr = _kwargs.get("KeyConditionExpression")
        if isinstance(expr, str):
            pk_val = expr
        elif expr is not None:
            pk_val = getattr(expr, "_values", [None, None])[1]
        else:
            pk_val = None
        items = [v for (pk, _sk), v in self.rows.items() if pk_val is None or pk == pk_val]
        return {"Items": items}


def _evt(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    headers = {}
    if user_id:
        headers["X-User-Id"] = user_id
    return {
        "rawPath": path,
        "headers": headers,
        "requestContext": {"http": {"method": method, "path": path}},
        "body": json.dumps(body) if body is not None else None,
    }


def test_health_endpoint() -> None:
    store = handler.StateStore(FakeDynamoTable())
    resp = handler.handle_request(_evt("GET", "/api/health"), store)
    assert resp["statusCode"] == 200
    payload = json.loads(resp["body"])
    assert payload["ok"] is True


def test_full_state_crud_flow() -> None:
    store = handler.StateStore(FakeDynamoTable())

    # Like & dislike songs
    r1 = handler.handle_request(_evt("PUT", "/api/feedback/vidA", {"status": "like"}), store)
    assert r1["statusCode"] == 200
    r2 = handler.handle_request(_evt("PUT", "/api/feedback/vidB", {"status": "dislike"}), store)
    assert r2["statusCode"] == 200

    # Create playlist
    r3 = handler.handle_request(
        _evt("POST", "/api/playlists", {"name": "Late Night Drift", "videoIds": ["vidA", "vidC"]}),
        store,
    )
    assert r3["statusCode"] == 201
    pl_id = json.loads(r3["body"])["playlist"]["id"]

    # Save bookmark
    r4 = handler.handle_request(
        _evt(
            "POST",
            "/api/bookmarks",
            {"name": "Ambient Bridge", "vector": [0.1, 0.2, 0.3, 0.4], "x": 0.25, "y": -0.5},
        ),
        store,
    )
    assert r4["statusCode"] == 201
    bm_id = json.loads(r4["body"])["bookmark"]["id"]

    # Save cursor
    r5 = handler.handle_request(
        _evt(
            "PUT",
            "/api/state/cursor",
            {"activeVector": [0.5, 0.5, 0.5, 0.5], "liveGravity": True, "discoverOnly": True},
        ),
        store,
    )
    assert r5["statusCode"] == 200

    # Hydrate full state
    state_resp = handler.handle_request(_evt("GET", "/api/state"), store)
    assert state_resp["statusCode"] == 200
    state = json.loads(state_resp["body"])
    assert state["userId"] == "nick"
    assert state["likes"] == ["vidA"]
    assert state["dislikes"] == ["vidB"]
    assert len(state["playlists"]) == 1
    assert state["playlists"][0]["name"] == "Late Night Drift"
    assert len(state["bookmarks"]) == 1
    assert state["cursor"]["liveGravity"] is True

    # Delete bookmark & playlist & clear feedback
    assert handler.handle_request(_evt("DELETE", f"/api/bookmarks/{bm_id}"), store)["statusCode"] == 200
    assert handler.handle_request(_evt("DELETE", f"/api/playlists/{pl_id}"), store)["statusCode"] == 200
    assert handler.handle_request(_evt("PUT", "/api/feedback/vidA", {"status": "none"}), store)["statusCode"] == 200

    state_after = json.loads(handler.handle_request(_evt("GET", "/api/state"), store)["body"])
    assert state_after["likes"] == []
    assert state_after["playlists"] == []
    assert state_after["bookmarks"] == []


def test_user_isolation_and_validation() -> None:
    store = handler.StateStore(FakeDynamoTable())
    handler.handle_request(_evt("PUT", "/api/feedback/vid1", {"status": "like"}, user_id="alice"), store)
    handler.handle_request(_evt("PUT", "/api/feedback/vid2", {"status": "like"}, user_id="bob"), store)

    alice = json.loads(handler.handle_request(_evt("GET", "/api/state", user_id="alice"), store)["body"])
    bob = json.loads(handler.handle_request(_evt("GET", "/api/state", user_id="bob"), store)["body"])
    assert alice["likes"] == ["vid1"]
    assert bob["likes"] == ["vid2"]

    bad_user = handler.handle_request(_evt("GET", "/api/state", user_id="../bad"), store)
    assert bad_user["statusCode"] == 400


def test_unliked_status_and_cursor_metadata_persistence() -> None:
    store = handler.StateStore(FakeDynamoTable())
    r = handler.handle_request(_evt("PUT", "/api/feedback/ytmLiked1", {"status": "unliked"}), store)
    assert r["statusCode"] == 200
    c = handler.handle_request(
        _evt(
            "PUT",
            "/api/state/cursor",
            {
                "activeVector": [0.5, 0.5, 0.5, 0.5],
                "liveGravity": False,
                "discoverMode": "new_songs",
                "statusLabel": "Cluster: Jazz",
            },
        ),
        store,
    )
    assert c["statusCode"] == 200
    state = json.loads(handler.handle_request(_evt("GET", "/api/state"), store)["body"])
    assert state["unliked"] == ["ytmLiked1"]
    assert state["cursor"]["discoverMode"] == "new_songs"
    assert state["cursor"]["statusLabel"] == "Cluster: Jazz"
