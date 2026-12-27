"""Fine-tune YOLO26 on the corrected labels.

    python scripts/train_detector.py --data data/dataset/dataset.yaml --device mps
"""

import argparse

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", default="data/dataset/dataset.yaml")
p.add_argument("--weights", default="yolo26n.pt")
p.add_argument("--epochs", type=int, default=80)
p.add_argument("--image-size", type=int, default=640)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--device", help="mps on Apple silicon, 0 for the first GPU, cpu")
args = p.parse_args()

from ultralytics import YOLO  # noqa: E402

model = YOLO(args.weights)
model.train(
    data=args.data, epochs=args.epochs, imgsz=args.image_size, batch=args.batch, device=args.device, patience=20
)
m = model.val(data=args.data, imgsz=args.image_size, device=args.device).box
print(f"\nmAP50 {m.map50:.3f}   mAP50-95 {m.map:.3f}   precision {m.mp:.3f}   recall {m.mr:.3f}")
print(f"weights: {model.trainer.best}")
