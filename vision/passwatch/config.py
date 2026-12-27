from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Everything a kitchen would want to change without touching code."""

    # The pass, as a polygon in 0..1 image coordinates.
    zone: tuple[tuple[float, float], ...] = ((0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95))

    # From someone who worked the line: 6 minutes is a warning, 10 is late.
    warn_s: float = 360.0
    late_s: float = 600.0

    # Share of the picture a dish must fill. Raise it to ignore sauce cups.
    min_area: float = 0.0

    # A plate must be visible this long before it counts, so a flicker is not a dish.
    confirm_s: float = 0.8
    # A plate may vanish this long (a hand, a person leaning in) before it counts as taken.
    # The wait still ends at the last moment it was seen, so a long grace delays the
    # alert but does not inflate the measured time.
    grace_s: float = 4.0

    # Longest blink during which a tracker number is still trusted for a moving plate.
    slide_gap_s: float = 0.5

    # Matching thresholds, see board.py.
    same_place_iou: float = 0.45
    unmoved_iou: float = 0.75
    same_place_share: float = 0.60
    # On nine food photos with shifted light and framing, the same dish scored 0.76 or
    # more and different dishes 0.49 or less. Re-check on footage from the real camera.
    min_similarity: float = 0.65

    def __post_init__(self) -> None:
        if len(self.zone) < 3:
            raise ValueError("zone needs at least three points")
        if not 0 < self.warn_s < self.late_s:
            raise ValueError("expected 0 < warn_s < late_s")
        if not 0 <= self.min_area < 1:
            raise ValueError("min_area is a share between 0 and 1")
        if self.confirm_s < 0 or self.grace_s < 0:
            raise ValueError("confirm_s and grace_s cannot be negative")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
        if "zone" in raw:
            raw["zone"] = tuple((float(x), float(y)) for x, y in raw["zone"])
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
