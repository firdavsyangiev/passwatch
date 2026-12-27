from __future__ import annotations

import sqlite3
import threading
from statistics import mean, median

SCHEMA = """
CREATE TABLE IF NOT EXISTS dishes (
    run_id    TEXT NOT NULL,
    dish_id   INTEGER NOT NULL,
    label     TEXT,
    placed_at REAL NOT NULL,          -- seconds since the epoch
    wait_s    REAL,                   -- NULL while it is still waiting
    level     TEXT NOT NULL DEFAULT 'ok',
    PRIMARY KEY (run_id, dish_id)
);
CREATE INDEX IF NOT EXISTS dishes_placed_at ON dishes (placed_at);
"""


class Store:
    def __init__(self, path: str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def record(self, run_id: str, events: list[dict], started_at: float) -> None:
        """started_at turns the seconds of a run into real time."""
        with self._lock, self._db:
            for e in events:
                key = (run_id, e["dish_id"])
                if e["kind"] == "placed":
                    self._db.execute(
                        "INSERT INTO dishes (run_id, dish_id, label, placed_at) VALUES (?, ?, ?, ?) "
                        "ON CONFLICT DO NOTHING",
                        (*key, e["label"], started_at + e["at"]),
                    )
                elif e["kind"] in ("warn", "late"):
                    self._db.execute("UPDATE dishes SET level = ? WHERE run_id = ? AND dish_id = ?", (e["kind"], *key))
                else:
                    self._db.execute(
                        "UPDATE dishes SET wait_s = ?, label = COALESCE(?, label) WHERE run_id = ? AND dish_id = ?",
                        (e["wait_s"], e["label"], *key),
                    )

    def finished(self, since: float, limit: int | None = None) -> list[dict]:
        sql = "SELECT * FROM dishes WHERE wait_s IS NOT NULL AND placed_at >= ? ORDER BY placed_at + wait_s DESC"
        args: list = [since]
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args)]

    def stats(self, since: float) -> dict:
        rows = self.finished(since)
        by_dish: dict[str, list[float]] = {}
        for r in rows:
            by_dish.setdefault(r["label"] or "unnamed", []).append(r["wait_s"])
        waits = [r["wait_s"] for r in rows]
        return {
            "picked_up": len(rows),
            "average_wait_s": round(mean(waits), 1) if waits else None,
            "median_wait_s": round(median(waits), 1) if waits else None,
            "longest_wait_s": round(max(waits), 1) if waits else None,
            "late": sum(r["level"] == "late" for r in rows),
            "by_dish": sorted(
                (
                    {"label": k, "picked_up": len(v), "average_wait_s": round(mean(v), 1)}
                    for k, v in by_dish.items()
                ),
                key=lambda d: -d["average_wait_s"],
            ),
        }
