"""Pull still frames out of videos for labelling, skipping frames that barely changed.

    python scripts/extract_frames.py data/videos/*.mp4 --out data/frames --every 1.0

Files are named <video>__<second>.jpg. The part before "__" is used later to keep all
frames of one video on the same side of the train/validation split.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("videos", nargs="+")
p.add_argument("--out", default="data/frames")
p.add_argument("--every", type=float, default=1.0, help="seconds between candidate frames")
p.add_argument("--min-change", type=float, default=2.0, help="mean grey-level change needed to keep a frame")
args = p.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for video in args.videos:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"skipped, cannot open: {video}")
        continue
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * args.every))
    kept, n, last = 0, 0, None
    while cap.grab():
        if n % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                small = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.int16)
                if last is None or np.abs(small - last).mean() >= args.min_change:
                    cv2.imwrite(str(out / f"{Path(video).stem}__{n / fps:07.1f}.jpg"), frame)
                    kept, last = kept + 1, small
        n += 1
    cap.release()
    print(f"{video}: kept {kept} frames")
