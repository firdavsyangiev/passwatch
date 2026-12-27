"""Video in, detections out, picture on top. The only module that needs YOLO and OpenCV."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator, Sequence

import cv2
import numpy as np

from .board import Box, Detection, Event, PassBoard
from .config import Config

# Works before any training: an open-vocabulary model that is told what to look for.
ZERO_SHOT_WEIGHTS = "yoloe-26s-seg.pt"
ZERO_SHOT_PROMPTS = ("plate of food", "bowl of food", "pan of food", "wooden box of food", "takeout box of food")
# Asked for only so that they are not mistaken for food, then thrown away.
ZERO_SHOT_IGNORE = ("empty plate", "empty bowl", "empty tray")

COLOURS = {"ok": (86, 163, 46), "warn": (32, 150, 240), "late": (48, 56, 214)}  # BGR


def look_of(frame: np.ndarray, box: Box) -> np.ndarray | None:
    """Colour histogram of the middle of the box, where the food is."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * 0.2, (y2 - y1) * 0.2
    crop = frame[
        max(0, int((y1 + my) * h)) : max(0, int((y2 - my) * h)),
        max(0, int((x1 + mx) * w)) : max(0, int((x2 - mx) * w)),
    ]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 3, 3], [0, 180, 0, 256, 0, 256]).ravel()
    return hist / hist.sum()


class PlateDetector:
    def __init__(
        self,
        weights: str = ZERO_SHOT_WEIGHTS,
        prompts: Sequence[str] | None = None,
        confidence: float = 0.35,
        tracker: str = "bytetrack.yaml",
        device: str | None = None,
        image_size: int = 640,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.zero_shot = "yoloe" in Path(weights).name and "-pf" not in Path(weights).name
        if self.zero_shot:
            self.model.set_classes([*(prompts or ZERO_SHOT_PROMPTS), *ZERO_SHOT_IGNORE])
        self.options = dict(
            conf=confidence, tracker=tracker, device=device, imgsz=image_size, persist=True, verbose=False
        )

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        # agnostic_nms: "plate of food" and "bowl of food" on one plate are one plate.
        return self._read(frame, self.model.track(frame, agnostic_nms=True, iou=0.5, **self.options)[0])

    def look(self, photo: np.ndarray) -> list[Detection]:
        """One photo on its own, without tracking."""
        options = {k: v for k, v in self.options.items() if k not in ("tracker", "persist")}
        return self._read(photo, self.model.predict(photo, agnostic_nms=True, iou=0.5, **options)[0])

    def _read(self, frame: np.ndarray, result) -> list[Detection]:
        out = []
        for b in result.boxes:
            if self.model.names[int(b.cls[0])] in ZERO_SHOT_IGNORE:
                continue
            box = tuple(float(v) for v in b.xyxyn[0])
            track_id = int(b.id[0]) if b.id is not None else None
            out.append(Detection(box, track_id, None, float(b.conf[0]), look_of(frame, box)))
        return out


class DishNamer:
    """Second stage: the crop of a dish goes through an image classifier.

    Uses the checkpoint written by scripts/train_dishes.py (MobileNetV2).
    """

    def __init__(self, weights: str, every_s: float = 0.5, min_confidence: float = 0.6, device: str = "cpu") -> None:
        import torch

        from .dishes import load_checkpoint

        self.torch = torch
        self.model, self.classes, self.prepare = load_checkpoint(weights, device)
        self.device, self.every_s, self.min_confidence = device, every_s, min_confidence
        self._last = -1e9

    def __call__(self, frame: np.ndarray, t: float, detections: list[Detection]) -> list[Detection]:
        if t - self._last < self.every_s or not detections:
            return detections
        self._last = t
        h, w = frame.shape[:2]
        crops, owners = [], []
        for i, d in enumerate(detections):
            x1, y1, x2, y2 = (int(v * s) for v, s in zip(d.box, (w, h, w, h)))
            crop = frame[max(0, y1) : y2, max(0, x1) : x2]
            if crop.size:
                crops.append(self.prepare(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                owners.append(i)
        if not crops:
            return detections
        with self.torch.inference_mode():
            p = self.model(self.torch.stack(crops).to(self.device)).softmax(1).cpu()
        named = list(detections)
        for i, row in zip(owners, p):
            best = int(row.argmax())
            if float(row[best]) >= self.min_confidence:
                named[i] = replace(detections[i], label=self.classes[best])
        return named


def frames(source: str | int, target_fps: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, frame). Files use their own clock, cameras use the wall clock."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video source: {source}")
    live = isinstance(source, int) or "://" in str(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start, n, due = time.monotonic(), 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            t = time.monotonic() - start if live else n / fps
            n += 1
            if target_fps and t + 1e-9 < due:
                continue
            if target_fps:
                due = max(due + 1 / target_fps, t)
            yield t, frame
    finally:
        cap.release()


def outline(photo: np.ndarray, found: Sequence[Detection]) -> np.ndarray:
    out = photo.copy()
    h, w = out.shape[:2]
    s = max(0.6, max(h, w) / 1500)
    for d in found:
        x1, y1, x2, y2 = (int(v * k) for v, k in zip(d.box, (w, h, w, h)))
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOURS["ok"], max(3, round(5 * s)), cv2.LINE_AA)
        text = f"dish {d.confidence:.0%}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, s, 1)
        pad = round(9 * s)
        x, y = min(x1, w - tw - 2 * pad), max(y1, 0)
        cv2.rectangle(out, (x, y), (x + tw + 2 * pad, y + th + base + 2 * pad), COLOURS["ok"], -1)
        cv2.putText(out, text, (x + pad, y + th + pad), cv2.FONT_HERSHEY_DUPLEX, s, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw(frame: np.ndarray, board: PassBoard) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    s = max(0.5, w / 1600)
    line = max(2, round(3 * s))
    font = cv2.FONT_HERSHEY_DUPLEX

    polygon = np.array([(x * w, y * h) for x, y in board.config.zone], np.int32)
    cv2.polylines(out, [polygon], True, (235, 235, 235), max(1, line // 2), cv2.LINE_AA)

    waiting = board.waiting()
    corners = {d.id: [int(v * k) for v, k in zip(d.box, (w, h, w, h))] for d in waiting}
    for d in waiting:
        x1, y1, x2, y2 = corners[d.id]
        hidden = d.last_seen < board.now
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOURS[d.level], 1 if hidden else line, cv2.LINE_AA)
    for d in waiting:  # labels last, so that no other box runs through them
        x1, y1 = corners[d.id][:2]
        wait = board.wait_of(d)
        text = f"#{d.id} {d.label + ' ' if d.label else ''}{int(wait // 60)}:{int(wait % 60):02d}"
        (tw, th), base = cv2.getTextSize(text, font, s, max(1, round(s)))
        pad = round(8 * s)
        top = max(0, y1 - th - base - 2 * pad)
        cv2.rectangle(out, (x1, top), (x1 + tw + 2 * pad, top + th + base + 2 * pad), COLOURS[d.level], -1)
        cv2.putText(out, text, (x1 + pad, top + th + pad), font, s, (255, 255, 255), max(1, round(s)), cv2.LINE_AA)
    return out


def run(
    source: str | int,
    detector: Callable[[np.ndarray], list[Detection]],
    config: Config,
    namer: DishNamer | None = None,
    target_fps: float | None = 10.0,
    output: str | None = None,
    on_update: Callable[[PassBoard, list[Event]], None] | None = None,
    show: bool = False,
) -> list[Event]:
    board = PassBoard(config)
    events: list[Event] = []
    writer = None
    try:
        for t, frame in frames(source, target_fps):
            detections = detector(frame)
            if namer:
                detections = namer(frame, t, detections)
            new = board.update(t, detections)
            events += new
            if on_update:
                on_update(board, new)
            if output or show:
                picture = draw(frame, board)
                if output:
                    if writer is None:
                        size = (picture.shape[1], picture.shape[0])
                        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), target_fps or 30.0, size)
                    writer.write(picture)
                if show:
                    cv2.imshow("PassWatch", picture)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return events
