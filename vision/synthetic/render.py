"""Film the 3D pass, together with the exact times of every dish.

    npm install && npm run build
    pip install playwright opencv-python numpy && playwright install chromium
    python render.py clips --out ../data/synthetic            # the three scenes in scenes.json
    python render.py photos --count 240 --out ../data/synthetic_photos   # labelled training images

These are drawings. They test the software against a known answer, they do not show how
it does in a real kitchen.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
SIZE = (1280, 720)
FPS = 15  # what many security cameras record


class Stage:
    def __enter__(self):
        self._pw = sync_playwright().start()
        flags = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
        self._browser = self._pw.chromium.launch(args=flags)
        return self

    def __exit__(self, *_):
        self._browser.close()
        self._pw.stop()

    def open(self, scene: dict):
        page = self._browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((HERE / "index.html").as_uri())
        page.evaluate("([d, w, h]) => Pass.setup(d, w, h)", [scene, *SIZE])
        if errors:
            raise RuntimeError(errors[0])
        return page


def shoot(page, t: float) -> np.ndarray:
    data = page.evaluate("t => { Pass.draw(t); return Pass.jpeg(); }", t)
    return cv2.imdecode(np.frombuffer(base64.b64decode(data.split(",")[1]), np.uint8), cv2.IMREAD_COLOR)


class Camera:
    """What a cheap camera adds: softness, darker corners, noise, a little flicker."""

    def __init__(self, seed: int, noise: float = 3.5) -> None:
        self.rng = np.random.default_rng(seed)
        h, w = SIZE[1], SIZE[0]
        y, x = np.mgrid[0:h, 0:w]
        d = ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2) / 0.5
        self.corners = cv2.merge([(255 * (1 - 0.28 * d)).astype(np.uint8)] * 3)
        self.grain = [self.rng.normal(0, noise, (h, w, 3)).astype(np.int8) for _ in range(12)]

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.multiply(cv2.GaussianBlur(frame, (3, 3), 0.7), self.corners, scale=1 / 255)
        grain = self.grain[self.rng.integers(len(self.grain))]
        grain = np.roll(grain, int(self.rng.integers(SIZE[0])), axis=1)
        return cv2.add(cv2.convertScaleAbs(frame, alpha=float(self.rng.normal(1, 0.006))), grain, dtype=cv2.CV_8U)


def clips(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = json.loads((HERE / "scenes.json").read_text())
    with Stage() as stage:
        for name in args.only or scenes:
            scene = scenes[name]
            page, camera, still = stage.open(scene), Camera(scene["seed"]), None
            part = out / f"{name}.part.mp4"
            encode = subprocess.Popen(
                f"ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s {SIZE[0]}x{SIZE[1]} -r {FPS} -i - "
                f"-c:v libx264 -crf 27 -preset veryfast -pix_fmt yuv420p {part}".split(),
                stdin=subprocess.PIPE,
            )
            for n in range(int(scene["seconds"] * FPS)):
                t = n / FPS
                if page.evaluate("t => Pass.moving(t)", t):
                    picture, still = shoot(page, t), None
                elif still is None:
                    picture = still = shoot(page, t)
                encode.stdin.write(cv2.cvtColor(camera(picture), cv2.COLOR_BGR2RGB).tobytes())
            encode.stdin.close()
            if encode.wait():
                raise RuntimeError("ffmpeg failed")
            part.rename(out / f"{name}.mp4")
            page.close()
            rows = [f"{d['placed']},{d['taken']},{d['kind']}" for d in scene["dishes"]]
            (out / f"{name}.csv").write_text("placed_s,taken_s,dish\n" + "\n".join(rows) + "\n")
            print(f"{name}: {scene['seconds']} s, {len(rows)} dishes", flush=True)


def random_scene(rng: random.Random) -> dict:
    slots = [(x, z) for z in (-1.3, 2.5) for x in (-5, 0, 5)]
    rng.shuffle(slots)
    dishes = []
    for x, z in slots[: rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5])]:
        at = [x + rng.uniform(-0.7, 0.7), z + rng.uniform(-0.5, 0.4)]
        # Times around 100 put some dishes in a hand and most on the counter.
        placed, taken = rng.choice([(50, 200), (50, 200), (50, 200), (100 + rng.uniform(-0.3, 0.7), 200), (50, 100 + rng.uniform(-0.6, 0.6))])
        dishes.append({"kind": rng.choice(["tacos", "fajita", "bowl", "nachos"]), "at": at, "placed": placed, "taken": taken, "turn": rng.uniform(-0.6, 0.6)})
    warm = rng.random()
    return {
        "seed": rng.randrange(10**6),
        "seconds": 1,
        "camera": [rng.uniform(-1.5, 1.5), rng.uniform(10.5, 13.5), rng.uniform(7.5, 11)],
        "light": {
            "color": "#%02x%02x%02x" % (255, int(250 - 40 * warm), int(240 - 90 * warm)),
            "key": rng.uniform(220, 620), "fill": rng.uniform(0.15, 0.7), "ambient": rng.uniform(0.18, 0.5), "exposure": rng.uniform(0.8, 1.1),
        },
        "dishes": dishes,
        "covers": [],
    }


def photos(args) -> None:
    rng, out = random.Random(args.seed), Path(args.out)
    with Stage() as stage:
        for n in range(args.count):
            side = "val" if n < args.count * 0.2 else "train"
            scene = random_scene(rng)
            page = stage.open(scene)
            picture = Camera(n, rng.uniform(2, 9))(shoot(page, 100.0))
            rows = []
            for b in page.evaluate("Pass.boxes()"):
                x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in b["box"])
                full = (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])
                if (x2 - x1) * (y2 - y1) < 0.4 * full:
                    continue  # mostly out of the picture
                rows.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
                kind = scene["dishes"][b["dish"]]["kind"]
                crop = picture[int(y1 * SIZE[1]) : int(y2 * SIZE[1]), int(x1 * SIZE[0]) : int(x2 * SIZE[0])]
                folder = out / "dishes" / kind
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{side}{n:04d}__{b['dish']}.jpg"), crop)
            for kind, suffix in (("images", ".jpg"), ("labels", ".txt")):
                (out / kind / side).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / side / f"{n:04d}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (out / "labels" / side / f"{n:04d}.txt").write_text("\n".join(rows))
            page.close()
            if (n + 1) % 40 == 0:
                print(f"{n + 1} photos", flush=True)
    (out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: dish\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("clips")
    c.add_argument("--out", default="../data/synthetic")
    c.add_argument("--only", nargs="*")
    c.set_defaults(func=clips)
    f = sub.add_parser("photos")
    f.add_argument("--out", default="../data/synthetic_photos")
    f.add_argument("--count", type=int, default=240)
    f.add_argument("--seed", type=int, default=5)
    f.set_defaults(func=photos)
    args = p.parse_args()
    args.func(args)
