from __future__ import annotations

import asyncio
import hmac
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .store import Store


class Dish(BaseModel):
    id: int
    label: str | None = Field(None, max_length=60)
    level: Literal["ok", "warn", "late"]
    wait_s: float = Field(ge=0)
    hidden: bool = False
    box: tuple[float, float, float, float]


class Snapshot(BaseModel):
    at: float = Field(ge=0)
    warn_s: float = Field(gt=0)
    late_s: float = Field(gt=0)
    dishes: list[Dish] = Field(max_length=200)


class Event(BaseModel):
    kind: Literal["placed", "warn", "late", "picked_up"]
    dish_id: int
    at: float = Field(ge=0)
    wait_s: float = Field(ge=0)
    label: str | None = Field(None, max_length=60)


class Ingest(BaseModel):
    run_id: str = Field(min_length=1, max_length=64)
    snapshot: Snapshot
    events: list[Event] = Field(default_factory=list, max_length=200)


class Hub:
    """The latest state, and everyone who is looking at it."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.latest: dict | None = None
        self.received_at = 0.0
        self.run_id: str | None = None
        self.started_at = 0.0

    def message(self) -> dict:
        return {
            "type": "board",
            "age_s": round(time.time() - self.received_at, 2) if self.latest else None,
            "board": self.latest,
        }

    async def send_all(self, message: dict) -> None:
        async def send(ws: WebSocket) -> None:
            try:
                await asyncio.wait_for(ws.send_json(message), timeout=2)
            except Exception:
                self.clients.discard(ws)

        await asyncio.gather(*(send(ws) for ws in list(self.clients)))


def create_app(db_path: str | None = None, token: str | None = None) -> FastAPI:
    token = token or os.environ.get("PASSWATCH_TOKEN")
    if not token:
        raise RuntimeError("Set PASSWATCH_TOKEN. Without it anyone could write to the board.")
    store = Store(db_path or os.environ.get("PASSWATCH_DB", "passwatch.db"))
    hub = Hub()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        store.close()

    app = FastAPI(title="PassWatch API", lifespan=lifespan)
    origins = os.environ.get("PASSWATCH_ORIGINS", "http://localhost:3000").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"], allow_headers=[])

    def camera_only(authorization: Annotated[str, Header()] = "") -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "wrong or missing token")

    @app.post("/api/ingest", status_code=204, dependencies=[Depends(camera_only)])
    async def ingest(body: Ingest) -> None:
        now = time.time()
        if body.run_id != hub.run_id:
            hub.run_id, hub.started_at = body.run_id, now - body.snapshot.at
        if body.events:
            store.record(body.run_id, [e.model_dump() for e in body.events], hub.started_at)
        hub.latest, hub.received_at = body.snapshot.model_dump(), now
        await hub.send_all(hub.message())
        if any(e.kind == "picked_up" for e in body.events):
            await hub.send_all({"type": "history_changed"})

    @app.get("/api/board")
    def board() -> dict:
        return hub.message()

    @app.get("/api/stats")
    def stats(hours: Annotated[float, Query(gt=0, le=24 * 31)] = 12) -> dict:
        return store.stats(time.time() - hours * 3600)

    @app.get("/api/history")
    def history(
        hours: Annotated[float, Query(gt=0, le=24 * 31)] = 12, limit: Annotated[int, Query(ge=1, le=500)] = 30
    ) -> list[dict]:
        return store.finished(time.time() - hours * 3600, limit)

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        origin = socket.headers.get("origin")
        if origin and origin not in origins:
            await socket.close(code=1008)
            return
        await socket.accept()
        hub.clients.add(socket)
        try:
            await socket.send_json(hub.message())
            while True:
                await socket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(socket)

    return app
