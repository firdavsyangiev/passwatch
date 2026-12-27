import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from passwatch_api.app import create_app

AUTH = {"Authorization": "Bearer secret"}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(str(tmp_path / "t.db"), token="secret")) as c:
        yield c


def body(events=(), dishes=(), at=10.0, run="r1"):
    return {
        "run_id": run,
        "snapshot": {"at": at, "warn_s": 120, "late_s": 240, "dishes": list(dishes)},
        "events": list(events),
    }


def event(kind, dish_id, at, wait_s, label=None):
    return {"kind": kind, "dish_id": dish_id, "at": at, "wait_s": wait_s, "label": label}


def test_refuses_to_start_without_a_token(monkeypatch):
    monkeypatch.delenv("PASSWATCH_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        create_app(":memory:")


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": "secret"}])
def test_ingest_needs_the_token(client, headers):
    assert client.post("/api/ingest", json=body(), headers=headers).status_code == 401


def test_a_dish_from_placed_to_stats(client):
    dish = {"id": 1, "label": "taco box", "level": "ok", "wait_s": 5, "box": [0.1, 0.1, 0.2, 0.2]}
    assert client.post("/api/ingest", json=body([event("placed", 1, 5, 0)], [dish]), headers=AUTH).status_code == 204
    assert client.get("/api/board").json()["board"]["dishes"][0]["label"] == "taco box"
    assert client.get("/api/stats").json()["picked_up"] == 0

    late = [event("warn", 1, 125, 120), event("late", 1, 245, 240), event("picked_up", 1, 255, 250, "taco box")]
    client.post("/api/ingest", json=body(late, at=256), headers=AUTH)
    stats = client.get("/api/stats").json()
    assert (stats["picked_up"], stats["late"], stats["average_wait_s"]) == (1, 1, 250)
    assert stats["by_dish"] == [{"label": "taco box", "picked_up": 1, "average_wait_s": 250.0}]
    assert client.get("/api/history").json()[0]["wait_s"] == 250


def test_two_runs_can_reuse_dish_numbers(client):
    for run in ("r1", "r2"):
        client.post("/api/ingest", json=body([event("placed", 1, 1, 0), event("picked_up", 1, 9, 8)], run=run), headers=AUTH)
    assert client.get("/api/stats").json()["picked_up"] == 2


def test_websocket_gets_the_board_and_updates(client):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json() == {"type": "board", "age_s": None, "board": None}
        client.post("/api/ingest", json=body(at=3), headers=AUTH)
        assert ws.receive_json()["board"]["at"] == 3


def test_websocket_rejects_other_sites(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()


def test_bad_input_is_rejected(client):
    assert client.post("/api/ingest", json=body([event("eaten", 1, 1, 1)]), headers=AUTH).status_code == 422
    assert client.get("/api/stats?hours=-1").status_code == 422
