"""Compare measured waits with the truth, from a stopwatch or from a simulation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Iterable, Sequence

from .board import Event, PassBoard
from .config import Config
from .simulate import random_scene


@dataclass(frozen=True)
class Wait:
    placed_at: float
    wait_s: float

    @property
    def taken_at(self) -> float:
        return self.placed_at + self.wait_s


@dataclass(frozen=True)
class Report:
    truth: int
    measured: int
    matched: int
    errors: tuple[float, ...]

    @property
    def missed(self) -> int:
        return self.truth - self.matched

    @property
    def extra(self) -> int:
        return self.measured - self.matched

    def summary(self) -> dict:
        e = [abs(x) for x in self.errors]
        return {
            "true_dishes": self.truth,
            "measured_dishes": self.measured,
            "matched": self.matched,
            "missed": self.missed,
            "extra": self.extra,
            "mean_abs_error_s": round(mean(e), 2) if e else None,
            "median_abs_error_s": round(median(e), 2) if e else None,
            "worst_error_s": round(max(e), 2) if e else None,
        }


def compare(truth: Sequence[Wait], measured: Sequence[Wait], tolerance_s: float = 2.0) -> Report:
    """Pair waits whose start *and* end are both within the tolerance.

    Requiring both ends is deliberate: a dish split in two, or two dishes merged into
    one, must count as wrong instead of as a pair with a large error.
    """
    pairs = sorted(
        (abs(a.placed_at - b.placed_at) + abs(a.taken_at - b.taken_at), i, k)
        for i, a in enumerate(truth)
        for k, b in enumerate(measured)
        if abs(a.placed_at - b.placed_at) <= tolerance_s and abs(a.taken_at - b.taken_at) <= tolerance_s
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    errors = []
    for _, i, k in pairs:
        if i in used_a or k in used_b:
            continue
        used_a.add(i)
        used_b.add(k)
        errors.append(measured[k].wait_s - truth[i].wait_s)
    return Report(len(truth), len(measured), len(errors), tuple(errors))


def waits_from_events(events: Iterable[Event | dict]) -> list[Wait]:
    out = []
    for e in events:
        d = e if isinstance(e, dict) else e.to_dict()
        if d["kind"] == "picked_up":
            out.append(Wait(d["at"] - d["wait_s"], d["wait_s"]))
    return out


def waits_from_csv(path: str | Path) -> list[Wait]:
    """Stopwatch notes: a CSV with the columns placed_s and taken_s."""
    with open(path, newline="") as f:
        return [Wait(float(r["placed_s"]), float(r["taken_s"]) - float(r["placed_s"])) for r in csv.DictReader(f)]


def simulate_many(scenes: int = 50, config: Config | None = None, first_seed: int = 0) -> dict:
    """The board against simply trusting tracker numbers, on the same random scenes."""
    totals = {"board": [], "tracker_ids_only": []}
    for seed in range(first_seed, first_seed + scenes):
        scene = random_scene(seed)
        truth = [Wait(d.placed_at, d.wait_s) for d in scene.dishes]
        board = PassBoard(config)
        events: list[Event] = []
        spans: dict[int, list[float]] = {}
        for t, detections in scene.frames():
            events += board.update(t, detections)
            for d in detections:
                if d.track_id is not None:
                    spans.setdefault(d.track_id, [t, t])[1] = t
        naive = [Wait(a, b - a) for a, b in spans.values() if b - a >= board.config.confirm_s]
        totals["board"].append(compare(truth, waits_from_events(events)))
        totals["tracker_ids_only"].append(compare(truth, naive))
    return {
        name: Report(
            sum(r.truth for r in reports),
            sum(r.measured for r in reports),
            sum(r.matched for r in reports),
            tuple(e for r in reports for e in r.errors),
        ).summary()
        for name, reports in totals.items()
    }
