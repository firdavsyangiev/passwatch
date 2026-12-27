"""A scripted pass with a known answer, for testing the logic without footage.

It produces the kind of input a detector and tracker really give: boxes that jitter,
frames where a plate is missed, hands that hide a plate for a few seconds, tracker
numbers that change afterwards, and plates replaced in the same spot.

Results on this are results on a simulation. They say the logic is right, not that the
detector works in a real kitchen.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from .board import Box, Detection

LABELS = ("tacos", "fajita", "bowl", "soup")


@dataclass
class ScriptedDish:
    placed_at: float
    taken_at: float
    centre: tuple[float, float]
    label: str
    look: np.ndarray
    hidden: list[tuple[float, float]] = field(default_factory=list)
    slide: tuple[float, float, float] | None = None  # at, dx, dy

    @property
    def wait_s(self) -> float:
        return self.taken_at - self.placed_at

    def box(self, t: float) -> Box:
        x, y = self.centre
        if self.slide:
            at, dx, dy = self.slide
            k = min(1.0, max(0.0, (t - at) / 1.0))
            x, y = x + dx * k, y + dy * k
        return (x - 0.07, y - 0.09, x + 0.07, y + 0.09)


@dataclass
class Scene:
    dishes: list[ScriptedDish]
    duration: float
    fps: float
    seed: int
    miss_rate: float = 0.06
    ghost_rate: float = 0.01

    def frames(self) -> Iterator[tuple[float, list[Detection]]]:
        rng = random.Random(self.seed + 1)
        track: dict[int, int] = {}
        was_hidden: dict[int, bool] = {}
        next_track = 1
        for n in range(int(self.duration * self.fps)):
            t = n / self.fps
            out: list[Detection] = []
            for i, d in enumerate(self.dishes):
                if not d.placed_at <= t <= d.taken_at:
                    continue
                if any(a <= t <= b for a, b in d.hidden):
                    was_hidden[i] = True
                    continue
                # Trackers usually hand out a new number after an occlusion.
                if i not in track or (was_hidden.pop(i, False) and rng.random() < 0.8):
                    track[i] = next_track
                    next_track += 1
                if rng.random() < self.miss_rate:
                    continue
                box = tuple(v + rng.gauss(0, 0.003) for v in d.box(t))
                noise = np.abs(d.look + np.array([rng.gauss(0, 0.004) for _ in d.look]))
                label = d.label if rng.random() < 0.85 else rng.choice(LABELS)
                out.append(Detection(box, track[i], label, 0.8, noise / noise.sum()))
            if rng.random() < self.ghost_rate:
                x, y = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
                out.append(Detection((x - 0.05, y - 0.06, x + 0.05, y + 0.06), None, None, 0.3))
            yield t, out


def _look(rng: random.Random, label: str) -> np.ndarray:
    """A colour histogram that depends on the dish, with some plate-to-plate variation."""
    base = random.Random(label)
    v = np.array([base.random() ** 3 + 0.02 for _ in range(24)])
    v *= np.array([rng.uniform(0.8, 1.2) for _ in range(24)])
    return v / v.sum()


def random_scene(seed: int, duration: float = 180.0, fps: float = 10.0) -> Scene:
    rng = random.Random(seed)
    slots = [(x, y) for y in (0.32, 0.7) for x in (0.15, 0.38, 0.62, 0.85)]
    dishes: list[ScriptedDish] = []
    for slot in slots:
        t = rng.uniform(1, 40)
        last_label = None
        while t < duration - 25:
            wait = rng.uniform(8, 80)
            taken = min(t + wait, duration - 8)
            label = rng.choice([x for x in LABELS if x != last_label])
            dish = ScriptedDish(t, taken, slot, label, _look(rng, label))
            if taken - t > 15 and rng.random() < 0.6:
                a = rng.uniform(t + 3, taken - 7)
                dish.hidden.append((a, a + rng.uniform(0.5, 3.5)))
            elif rng.random() < 0.3:
                dish.slide = (rng.uniform(t + 2, taken - 3), rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03))
            dishes.append(dish)
            last_label = label
            # Sometimes the next plate lands in the same spot almost at once.
            t = taken + (rng.uniform(0.6, 2.5) if rng.random() < 0.25 else rng.uniform(6, 60))
    dishes.sort(key=lambda d: d.placed_at)
    return Scene(dishes, duration, fps, seed)
