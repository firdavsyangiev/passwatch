"""Draft labels with an open-vocabulary model, so labelling becomes checking.

    python scripts/autolabel.py --images data/frames --out data/dataset

Writes a YOLO dataset with one class, "dish" (a container with food in it). Empty plates
are left unlabelled on purpose. Look through data/dataset/preview and fix the .txt files
in any YOLO-format labelling tool before training: these drafts do contain mistakes.
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2

from passwatch.video import ZERO_SHOT_IGNORE, ZERO_SHOT_PROMPTS, ZERO_SHOT_WEIGHTS

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--images", default="data/frames")
p.add_argument("--out", default="data/dataset")
p.add_argument("--weights", default=ZERO_SHOT_WEIGHTS)
p.add_argument("--confidence", type=float, default=0.3)
p.add_argument("--val", type=float, default=0.2, help="share of groups kept for validation")
p.add_argument("--overwrite", action="store_true", help="replace labels that may have been corrected by hand")
args = p.parse_args()

from ultralytics import YOLO  # noqa: E402  (slow import, after --help)

images = sorted(f for f in Path(args.images).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
if not images:
    raise SystemExit(f"no images in {args.images}")
out = Path(args.out)
if any(out.glob("labels/*/*.txt")) and not args.overwrite:
    raise SystemExit(f"{out} already has labels. Use --overwrite to throw them away.")
shutil.rmtree(out, ignore_errors=True)


def group(f: Path) -> str:
    return f.stem.split("__")[0]


# Frames of one video look alike. Splitting them across both sides would flatter the score.
groups = sorted({group(f) for f in images})
random.Random(0).shuffle(groups)
val_groups = set(groups[: max(1, round(len(groups) * args.val))]) if len(groups) > 1 else set()

model = YOLO(args.weights)
model.set_classes([*ZERO_SHOT_PROMPTS, *ZERO_SHOT_IGNORE])
boxes_total = empty = 0
for f in images:
    side = "val" if group(f) in val_groups else "train"
    for kind in ("images", "labels"):
        (out / kind / side).mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(exist_ok=True)
    result = model.predict(str(f), conf=args.confidence, iou=0.5, agnostic_nms=True, verbose=False)[0]
    keep = [b for b in result.boxes if model.names[int(b.cls[0])] not in ZERO_SHOT_IGNORE]
    shutil.copy2(f, out / "images" / side / f.name)
    rows = ["0 " + " ".join(f"{v:.6f}" for v in b.xywhn[0].tolist()) for b in keep]
    (out / "labels" / side / f"{f.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    picture = result.orig_img.copy()
    for b in keep:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        cv2.rectangle(picture, (x1, y1), (x2, y2), (46, 163, 86), max(2, picture.shape[1] // 400))
    cv2.imwrite(str(out / "preview" / f"{side}_{f.name}"), picture)
    boxes_total += len(keep)
    empty += not keep

(out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/{'val' if val_groups else 'train'}\nnames:\n  0: dish\n")
print(f"{len(images)} images, {boxes_total} draft boxes, {empty} images without a dish")
if not val_groups:
    print("warning: only one group of images, so there is no honest validation set yet. Add another video.")
