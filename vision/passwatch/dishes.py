"""The dish classifier: MobileNetV2 with a new last layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build(classes: int, pretrained: bool) -> nn.Module:
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
    return model


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(180),  # a plate has no right way up
            transforms.ColorJitter(0.3, 0.3, 0.2, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def save_checkpoint(path: str | Path, model: nn.Module, classes: list[str], report: dict) -> None:
    # The class names travel with the weights, so the order can never drift apart.
    torch.save({"classes": classes, "state": model.state_dict(), "report": report}, path)


def load_checkpoint(path: str | Path, device: str = "cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = build(len(data["classes"]), pretrained=False)
    model.load_state_dict(data["state"])
    to_tensor = eval_transform()

    def prepare(rgb: np.ndarray) -> torch.Tensor:
        return to_tensor(Image.fromarray(rgb))

    return model.to(device).eval(), data["classes"], prepare
