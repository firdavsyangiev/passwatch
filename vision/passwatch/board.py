"""The part that decides what is happening at the pass.

A detector says "there is a plate here in this frame". A tracker adds a number to it.
Neither knows whether that is the same dish as four seconds ago, before a cook leaned
over it. This module does that, and keeps the clock.

Plates at a pass mostly sit still, so *where* a plate is says more about its identity
than the tracker's number does. Matching therefore goes in this order:

1. same place as a dish seen a moment ago
2. same tracker number, for a plate that is being slid along right now
3. same *resting* place as a dish that is briefly hidden, if it also looks the same

Step 3 compares colour. Without it, taking one plate away and putting another down in
the same spot would read as a single dish that waited twice as long.

It also uses the place where the plate last stood still, not where it was last seen.
Plates tend to leave and arrive along the same path, and trackers like to give the new
one the old number, so the last sighting of a plate on its way out is a trap.

No video or model code in here: it takes boxes and timestamps, so it can be tested
without a camera.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

import numpy as np

from .config import Config

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in 0..1
Level = Literal["ok", "warn", "late"]
EventKind = Literal["placed", "warn", "late", "picked_up"]


@dataclass(frozen=True)
class Detection:
    box: Box
    track_id: int | None = None
    label: str | None = None
    confidence: float = 1.0
    # Colour histogram of the plate, normalised to sum to 1. Optional.
    look: np.ndarray | None = None


@dataclass
class Dish:
    id: int
    box: Box
    track_id: int | None
    placed_at: float
    last_seen: float
    confirmed: bool = False
    level: Level = "ok"
    look: np.ndarray | None = None
    rest: Box | None = None  # where it last stood still
    votes: Counter = field(default_factory=Counter)

    @property
    def label(self) -> str | None:
        return self.votes.most_common(1)[0][0] if self.votes else None


@dataclass(frozen=True)
class Event:
    kind: EventKind
    dish_id: int
    at: float
    wait_s: float
    label: str | None = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "dish_id": self.dish_id,
            "at": round(self.at, 3),
            "wait_s": round(self.wait_s, 3),
            "label": self.label,
        }


def iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Histogram overlap, 0..1. Unknown looks count as a match."""
    if a is None or b is None:
        return 1.0
    return float(np.minimum(a, b).sum())


def inside(point: tuple[float, float], polygon: Sequence[tuple[float, float]]) -> bool:
    x, y = point
    hit = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


class PassBoard:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()
        self.dishes: dict[int, Dish] = {}
        self.now = 0.0
        self._next_id = 1

    # -- reading ---------------------------------------------------------------

    def waiting(self) -> list[Dish]:
        """Confirmed dishes, longest wait first."""
        return sorted((d for d in self.dishes.values() if d.confirmed), key=lambda d: d.placed_at)

    def wait_of(self, dish: Dish) -> float:
        return max(0.0, self.now - dish.placed_at)

    def snapshot(self) -> dict:
        return {
            "at": round(self.now, 3),
            "warn_s": self.config.warn_s,
            "late_s": self.config.late_s,
            "dishes": [
                {
                    "id": d.id,
                    "label": d.label,
                    "level": d.level,
                    "wait_s": round(self.wait_of(d), 2),
                    "hidden": d.last_seen < self.now,
                    "box": [round(v, 4) for v in d.box],
                }
                for d in self.waiting()
            ],
        }

    # -- writing ---------------------------------------------------------------

    def update(self, at: float, detections: Iterable[Detection]) -> list[Event]:
        if at < self.now:
            raise ValueError(f"time went backwards: {at} < {self.now}")
        previous, self.now = self.now, at

        zone = self.config.zone
        seen = [d for d in detections if inside(((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2), zone)]

        # Expire first. Otherwise, after a gap in the video, a new plate could
        # inherit the clock of one that left long ago.
        events = self._expire()
        for dish_id, det in self._match(seen, previous):
            if dish_id is None:
                self._add(det)
            else:
                self._refresh(self.dishes[dish_id], det)

        events += self._advance()
        return events

    # -- internals -------------------------------------------------------------

    def _match(self, seen: list[Detection], previous: float) -> list[tuple[int | None, Detection]]:
        cfg = self.config
        visible = {i for i, d in self.dishes.items() if d.last_seen >= previous}
        moving = {i for i, d in self.dishes.items() if self.now - d.last_seen <= cfg.slide_gap_s}
        hidden = set(self.dishes) - visible
        free_det = set(range(len(seen)))
        free_dish = set(self.dishes)
        out: list[tuple[int | None, Detection]] = []

        def take(pairs: list[tuple[float, int, int]]) -> None:
            for _, dish_id, k in sorted(pairs, reverse=True):
                if dish_id in free_dish and k in free_det:
                    free_dish.discard(dish_id)
                    free_det.discard(k)
                    out.append((dish_id, seen[k]))

        def by_place(ids: set[int], threshold: float, resting: bool) -> list[tuple[float, int, int]]:
            pairs = []
            for i in ids & free_dish:
                dish = self.dishes[i]
                place = (dish.rest or dish.box) if resting else dish.box
                for k in free_det:
                    overlap = iou(place, seen[k].box)
                    if overlap < threshold:
                        continue
                    if resting and similarity(dish.look, seen[k].look) < cfg.min_similarity:
                        continue
                    pairs.append((overlap, i, k))
            return pairs

        take(by_place(visible, cfg.same_place_iou, resting=False))
        take(
            [
                (iou(self.dishes[i].box, seen[k].box), i, k)
                for i in moving & free_dish
                for k in free_det
                if seen[k].track_id is not None
                and seen[k].track_id == self.dishes[i].track_id
                and similarity(self.dishes[i].look, seen[k].look) >= cfg.min_similarity
            ]
        )
        take(by_place(hidden, cfg.relink_iou, resting=True))

        out += [(None, seen[k]) for k in sorted(free_det)]
        return out

    def _add(self, det: Detection) -> None:
        dish = Dish(self._next_id, det.box, det.track_id, self.now, self.now, look=det.look)
        if det.label:
            dish.votes[det.label] += 1
        self.dishes[dish.id] = dish
        self._next_id += 1

    def _refresh(self, dish: Dish, det: Detection) -> None:
        if iou(dish.box, det.box) >= 0.85:
            dish.rest = det.box
        dish.box = det.box
        dish.track_id = det.track_id
        dish.last_seen = self.now
        if det.label:
            dish.votes[det.label] += 1
        if det.look is not None:
            # Drift slowly: a hand over the plate must not become its new look.
            dish.look = det.look if dish.look is None else 0.95 * dish.look + 0.05 * det.look

    def _expire(self) -> list[Event]:
        events = []
        for dish in list(self.dishes.values()):
            gone_for = self.now - dish.last_seen
            limit = self.config.grace_s if dish.confirmed else self.config.confirm_s
            if gone_for <= limit:
                continue
            del self.dishes[dish.id]
            if dish.confirmed:
                wait = dish.last_seen - dish.placed_at
                events.append(Event("picked_up", dish.id, dish.last_seen, wait, dish.label))
        return events

    def _advance(self) -> list[Event]:
        cfg, events = self.config, []
        for dish in sorted(self.dishes.values(), key=lambda d: d.id):
            visible_for = dish.last_seen - dish.placed_at
            if not dish.confirmed:
                if visible_for < cfg.confirm_s:
                    continue
                dish.confirmed = True
                events.append(Event("placed", dish.id, dish.placed_at, 0.0, dish.label))
            # A hidden plate may already be gone, so do not raise an alarm about it.
            if dish.last_seen < self.now:
                continue
            wait = self.wait_of(dish)
            if dish.level == "ok" and wait >= cfg.warn_s:
                dish.level = "warn"
                events.append(Event("warn", dish.id, self.now, wait, dish.label))
            if dish.level == "warn" and wait >= cfg.late_s:
                dish.level = "late"
                events.append(Event("late", dish.id, self.now, wait, dish.label))
        return events
