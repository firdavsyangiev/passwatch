from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

from .board import PassBoard
from .config import Config


def _publisher(args):
    if not args.api:
        return None
    from .publish import Publisher

    token = os.environ.get("PASSWATCH_TOKEN")
    if not token:
        sys.exit("Set PASSWATCH_TOKEN to the same value the API uses.")
    return Publisher(args.api, token, run_id=uuid.uuid4().hex[:12])


def _report_failures(pub) -> None:
    if pub:
        pub.close()
        if pub.failed:
            print(f"warning: {pub.failed} updates did not reach the API ({pub.last_error})", file=sys.stderr)


def _prompts(args) -> list[str] | None:
    if not args.look_for:
        return None
    from .video import ZERO_SHOT_PROMPTS

    return [*ZERO_SHOT_PROMPTS, *args.look_for]


def cmd_run(args) -> None:
    from .video import DishNamer, PlateDetector, run

    config = Config.load(args.config) if args.config else Config()
    source = int(args.source) if args.source.isdigit() else args.source
    detector = PlateDetector(args.weights, _prompts(args), args.confidence, args.tracker, args.device)
    namer = DishNamer(args.dish_weights) if args.dish_weights else None
    pub = _publisher(args)
    events = run(source, detector, config, namer, args.fps, args.output, pub, args.show)
    _report_failures(pub)
    if args.events:
        with open(args.events, "w") as f:
            f.writelines(json.dumps(e.to_dict()) + "\n" for e in events)
    taken = [e for e in events if e.kind == "picked_up"]
    print(f"{len(taken)} dishes picked up")
    for e in taken:
        print(f"  #{e.dish_id:<3} {e.label or '-':<10} waited {e.wait_s:6.1f} s")


def cmd_photo(args) -> None:
    """Find the dishes in still photos. A photo has no time in it, so there is no clock."""
    from pathlib import Path

    import cv2

    from .video import PlateDetector, outline

    detector = PlateDetector(args.weights, _prompts(args), args.confidence, device=args.device)
    for name in args.photos:
        picture = cv2.imread(name)
        if picture is None:
            sys.exit(f"cannot read {name}")
        found = [d for d in detector.look(picture) if d.area >= args.min_area]
        out = Path(args.out) / f"{Path(name).stem}_found.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), outline(picture, found), [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(f"{name}: {len(found)} found, saved {out}")


def cmd_demo(args) -> None:
    """Play a simulated service into the API, so the dashboard can be seen without a camera."""
    from .simulate import random_scene

    config = Config(warn_s=25, late_s=45)
    pub = _publisher(args)
    board = PassBoard(config)
    scene = random_scene(args.seed, duration=args.duration)
    start = time.monotonic()
    for t, detections in scene.frames():
        delay = t / args.speed - (time.monotonic() - start)
        if delay > 0:
            time.sleep(delay)
        events = board.update(t, detections)
        for e in events:
            print(f"{t:6.1f}s  {e.kind:<10} #{e.dish_id} {e.label or ''}")
        if pub:
            pub(board, events)
    _report_failures(pub)


def cmd_evaluate(args) -> None:
    from .evaluate import compare, simulate_many, waits_from_csv, waits_from_events

    if args.simulate:
        print(json.dumps(simulate_many(args.simulate, first_seed=args.seed), indent=2))
        return
    if not (args.events and args.truth):
        sys.exit("evaluate needs --events and --truth, or --simulate N")
    with open(args.events) as f:
        measured = waits_from_events(json.loads(line) for line in f if line.strip())
    print(json.dumps(compare(waits_from_csv(args.truth), measured, args.tolerance).summary(), indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="passwatch")
    sub = p.add_subparsers(required=True)

    r = sub.add_parser("run", help="watch a video file, a camera (0) or a stream URL")
    r.add_argument("source")
    r.add_argument("--weights", default="yoloe-26s-seg.pt")
    r.add_argument("--look-for", nargs="+", metavar="FOOD", help="also look for these, for example bread banana (only without trained weights)")
    r.add_argument("--dish-weights", help="image classifier that names the dish")
    r.add_argument("--confidence", type=float, default=0.35)
    r.add_argument("--tracker", default="bytetrack.yaml")
    r.add_argument("--device", help="cpu, mps (Apple), 0 (first GPU)")
    r.add_argument("--fps", type=float, default=10.0, help="frames per second to analyse")
    r.add_argument("--config")
    r.add_argument("--output", help="write an annotated .mp4")
    r.add_argument("--events", help="write events as .jsonl")
    r.add_argument("--api", help="for example http://localhost:8000")
    r.add_argument("--show", action="store_true")
    r.set_defaults(func=cmd_run)

    f = sub.add_parser("photo", help="find the dishes in still photos")
    f.add_argument("photos", nargs="+")
    f.add_argument("--out", default="data/found")
    f.add_argument("--look-for", nargs="+", metavar="FOOD", help="also look for these, for example bread banana (only without trained weights)")
    f.add_argument("--weights", default="yoloe-26s-seg.pt")
    f.add_argument("--confidence", type=float, default=0.35)
    f.add_argument("--min-area", type=float, default=0.0, help="share of the photo a dish must fill, to skip sauce cups")
    f.add_argument("--device")
    f.set_defaults(func=cmd_photo)

    d = sub.add_parser("demo", help="play a simulated service")
    d.add_argument("--api")
    d.add_argument("--seed", type=int, default=3)
    d.add_argument("--duration", type=float, default=180)
    d.add_argument("--speed", type=float, default=1.0)
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("evaluate", help="compare measured waits with stopwatch notes")
    e.add_argument("--events")
    e.add_argument("--truth", help="CSV with placed_s,taken_s")
    e.add_argument("--tolerance", type=float, default=2.0)
    e.add_argument("--simulate", type=int, metavar="N", help="N random simulated scenes instead")
    e.add_argument("--seed", type=int, default=1000)
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
