"""Train the classifier that names a dish.

    data/dishes/taco_box/*.jpg
    data/dishes/fajita/*.jpg
    ...
    python scripts/train_dishes.py --data data/dishes --out dishes.pt

Stops if a class folder is too small, instead of quietly training without it.
"""

import argparse
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from passwatch.dishes import build, eval_transform, save_checkpoint, train_transform

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", default="data/dishes")
p.add_argument("--out", default="dishes.pt")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--min-images", type=int, default=20)
p.add_argument("--val", type=float, default=0.2)
p.add_argument("--from-scratch", action="store_true", help="do not download ImageNet weights (much worse, for testing)")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

random.seed(0)
torch.manual_seed(0)

folders = sorted(d for d in Path(args.data).iterdir() if d.is_dir())
classes = [d.name for d in folders]
if len(classes) < 2:
    raise SystemExit("need at least two class folders")

train, val = [], []
for label, folder in enumerate(folders):
    files = []
    for f in sorted(folder.iterdir()):
        try:
            with Image.open(f) as im:
                im.verify()
            files.append(f)
        except Exception:
            print(f"skipped, not a readable image: {f}")
    if len(files) < args.min_images:
        raise SystemExit(f"{folder.name}: {len(files)} images, need {args.min_images}. Add more or remove the folder.")
    # Same rule as for the detector: one video never lands on both sides.
    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(f.stem.split("__")[0] if "__" in f.stem else f.stem, []).append(f)
    names = sorted(groups)
    random.shuffle(names)
    held = 0
    for name in names:
        side = val if held < args.val * len(files) and len(names) > 1 else train
        held += len(groups[name]) if side is val else 0
        side += [(f, label) for f in groups[name]]


class Photos(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, label = self.items[i]
        with Image.open(f) as im:
            return self.transform(im.convert("RGB")), label


train_loader = DataLoader(Photos(train, train_transform()), batch_size=args.batch, shuffle=True)
val_loader = DataLoader(Photos(val, eval_transform()), batch_size=args.batch)
counts = torch.bincount(torch.tensor([y for _, y in train]), minlength=len(classes)).float()

model = build(len(classes), pretrained=not args.from_scratch).to(args.device)
loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (len(classes) * counts)).to(args.device))
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

best = -1.0
for epoch in range(args.epochs):
    model.train()
    total = 0.0
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(x.to(args.device)), y.to(args.device))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)

    model.eval()
    confusion = torch.zeros(len(classes), len(classes), dtype=torch.int64)
    with torch.inference_mode():
        for x, y in val_loader:
            for truth, guess in zip(y, model(x.to(args.device)).argmax(1).cpu()):
                confusion[truth, guess] += 1
    recall = (confusion.diag() / confusion.sum(1).clamp(min=1)).tolist()
    balanced = sum(recall) / len(recall)
    print(f"epoch {epoch + 1:>2}  loss {total / len(train):.3f}  balanced accuracy {balanced:.3f}")
    if balanced > best:
        best = balanced
        report = {
            "balanced_accuracy": balanced,
            "recall": dict(zip(classes, recall)),
            "confusion": confusion.tolist(),
            "train_images": len(train),
            "val_images": len(val),
        }
        save_checkpoint(args.out, model, classes, report)

print(f"\nbest balanced accuracy {best:.3f} on {len(val)} held-out images, saved to {args.out}")
for name, r in report["recall"].items():
    print(f"  {name:<16} recall {r:.2f}")
