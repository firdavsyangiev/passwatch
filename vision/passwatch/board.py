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

When something shows up where a dish was hidden, it is not always clear at once what it
is: with an arm still half over it, the old dish looks like a new one. So a newcomer in
the place of a hidden dish has to wait. Either it comes to look like the old dish, and
the two are joined, or the grace period runs out, and it was a new dish all along.

The clock covers the time a dish stands still. Being carried in or out is not waiting,
and a dish that is only carried past the camera never counts at all.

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

    @property
    def area(self) -> float:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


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
    still_since: float = 0.0
    still_until: float = 0.0
    first_box: Box | None = None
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


def within(inner: Box, outer: Box) -> float:
    """Share of the smaller box that the two have in common. Half a dish is still in its place."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((b[2] - b[0]) * (b[3] - b[1]) for b in (inner, outer))
    return w * h / smaller if smaller > 0 else 0.0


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
        seen = [
            d
            for d in detections
            if inside(((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2), zone) and d.area >= self.config.min_area
        ]

        # Expire first. Otherwise, after a gap in the video, a new plate could
        # inherit the clock of one that left long ago.
        events = self._expire(previous)
        for dish_id, det in self._match(seen, previous):
            if dish_id is None:
                self._add(det)
            else:
                self._refresh(self.dishes[dish_id], det)

        self._join()
        events += self._advance()
        return events

    # -- internals -------------------------------------------------------------

    def _match(self, seen: list[Detection], previous: float) -> list[tuple[int | None, Detection]]:
        cfg = self.config
        recent = {i for i, d in self.dishes.items() if d.last_seen >= previous or self.now - d.last_seen <= cfg.slide_gap_s}
        hidden = {i for i, d in self.dishes.items() if d.last_seen < previous}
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
                for k in free_det:
                    overlap = within(seen[k].box, dish.rest) if resting else iou(dish.box, seen[k].box)
                    if overlap < threshold:
                        continue
                    # A box that has not moved is the same dish, even with a hand on it.
                    # One that has moved may be another dish being carried across.
                    certain = not resting and overlap >= cfg.unmoved_iou
                    if not certain and similarity(dish.look, seen[k].look) < cfg.min_similarity:
                        continue
                    pairs.append((overlap, i, k))
            return pairs

        take(by_place(recent, cfg.same_place_iou, resting=False))
        take(
            [
                (iou(self.dishes[i].box, seen[k].box), i, k)
                for i in recent & free_dish
                for k in free_det
                if seen[k].track_id is not None
                and seen[k].track_id == self.dishes[i].track_id
                and similarity(self.dishes[i].look, seen[k].look) >= cfg.min_similarity
            ]
        )
        take(by_place(hidden, cfg.same_place_share, resting=True))

        # Part of a dish that was just recognised, such as the half left of an arm, is not another dish.
        known = [self.dishes[i].rest for i, _ in out if self.dishes[i].confirmed]
        out += [
            (None, seen[k])
            for k in sorted(free_det)
            if not any(within(seen[k].box, place) >= cfg.same_place_share for place in known)
        ]
        return out

    def _add(self, det: Detection) -> None:
        dish = Dish(self._next_id, det.box, det.track_id, self.now, self.now, look=det.look)
        dish.rest = dish.first_box = det.box
        dish.still_since = dish.still_until = self.now
        if det.label:
            dish.votes[det.label] += 1
        self.dishes[dish.id] = dish
        self._next_id += 1

    def _refresh(self, dish: Dish, det: Detection) -> None:
        if iou(dish.rest, det.box) >= self.config.unmoved_iou:
            dish.still_until = self.now
            dish.rest = tuple(0.8 * a + 0.2 * b for a, b in zip(dish.rest, det.box))
        elif iou(dish.box, det.box) >= 0.85:  # it moved, and has stopped
            dish.rest = det.box
            dish.still_since = dish.still_until = self.now
        dish.box = det.box
        dish.track_id = det.track_id
        dish.last_seen = self.now
        if det.label:
            dish.votes[det.label] += 1
        if det.look is None:
            return
        if dish.look is None:
            dish.look = det.look
        elif not dish.confirmed:
            # Still settling: an arm may just be moving off it, so trust what is seen now.
            dish.look = 0.5 * dish.look + 0.5 * det.look
        elif similarity(dish.look, det.look) >= self.config.min_similarity:
            dish.look = 0.95 * dish.look + 0.05 * det.look

    def _newcomer(self, hidden: Dish) -> Dish | None:
        """An unconfirmed dish that turned up right where a confirmed one was last at rest.

        One that was seen on its way there is not in doubt: it is another dish.
        """
        place = hidden.rest
        rivals = [
            d
            for d in self.dishes.values()
            if not d.confirmed and d.placed_at > hidden.last_seen and within(d.first_box, place) >= self.config.same_place_share
        ]
        return max(rivals, key=lambda d: iou(place, d.box), default=None)

    def _hidden(self) -> list[Dish]:
        return [d for d in self.dishes.values() if d.confirmed and d.last_seen < self.now]

    def _join(self) -> None:
        # The dish itself is in view again, so whatever was seen in its place was part of it.
        for old in [d for d in self.dishes.values() if d.confirmed and d.last_seen == self.now]:
            for new in [d for d in self.dishes.values() if not d.confirmed]:
                if within(new.box, old.rest) >= self.config.same_place_share:
                    del self.dishes[new.id]
        for old in self._hidden():
            new = self._newcomer(old)
            if new is None or similarity(old.look, new.look) < self.config.min_similarity:
                continue
            old.box, old.track_id, old.last_seen = new.box, new.track_id, new.last_seen
            old.rest, old.still_until = new.rest, new.still_until
            old.votes += new.votes
            del self.dishes[new.id]

    def _expire(self, previous: float) -> list[Event]:
        events = []
        for dish in list(self.dishes.values()):
            if dish.confirmed:
                since, limit = dish.last_seen, self.config.grace_s
                rival = self._newcomer(dish)
                if rival is not None and rival.last_seen >= previous:
                    since = rival.placed_at  # give the two a chance to turn out the same
            else:
                since, limit = dish.last_seen, self.config.confirm_s
            if self.now - since <= limit:
                continue
            del self.dishes[dish.id]
            if dish.confirmed:
                wait = dish.still_until - dish.placed_at
                events.append(Event("picked_up", dish.id, dish.still_until, wait, dish.label))
        return events

    def _advance(self) -> list[Event]:
        cfg, events = self.config, []
        undecided = {new.id for old in self._hidden() if (new := self._newcomer(old))}
        for dish in sorted(self.dishes.values(), key=lambda d: d.id):
            if not dish.confirmed:
                still_for = dish.still_until - dish.still_since
                if dish.still_until < self.now or still_for < cfg.confirm_s or dish.id in undecided:
                    continue
                dish.confirmed = True
                dish.placed_at = dish.still_since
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
