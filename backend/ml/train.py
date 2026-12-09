"""Training script for DenseNet-121 (primary) and Swin-T (comparison) Chest X-ray models.

Requires explicit train and validation CSV manifests with columns:
`image_path` plus the 14 binary pathology columns defined in `app.ml.constants.CXR_LABELS`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.constants import CXR_LABELS
from app.ml.evaluation import evaluate_multilabel_predictions, tune_thresholds_on_validation
from app.ml.models import DenseNet121CXR, SwinTransformerCXR
from app.ml.preprocessing import (
    build_inference_transform,
    build_training_transform,
    decode_xray_to_rgb,
)


class CXRManifestDataset(Dataset):
    """Dataset reading image paths and multi-label targets from a CSV manifest."""

    def __init__(self, csv_path: Path, transform, labels: list[str] | None = None) -> None:
        self.samples: list[tuple[Path, np.ndarray]] = []
        self.transform = transform
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"Empty CSV header in {csv_path}")
            self.labels = labels or [col for col in reader.fieldnames if col != "image_path"]
            for row in reader:
                img_path = Path(row["image_path"])
                target = np.array([float(row[label]) for label in self.labels], dtype=np.float32)
                self.samples.append((img_path, target))
        if not self.samples:
            raise ValueError(f"No samples found in {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, target = self.samples[idx]
        suffix = img_path.suffix.lower()
        fmt = "DICOM" if suffix in (".dcm", ".dicom") else ("PNG" if suffix == ".png" else "JPEG")
        rgb, _ = decode_xray_to_rgb(img_path.read_bytes(), fmt)
        return self.transform(rgb), torch.from_numpy(target)


def build_model(arch: str, imagenet_init: bool, num_classes: int = len(CXR_LABELS)) -> nn.Module:
    if arch == "densenet121":
        return DenseNet121CXR(num_classes=num_classes, use_imagenet_init=imagenet_init)
    if arch == "swin_t":
        return SwinTransformerCXR(num_classes=num_classes, use_imagenet_init=imagenet_init)
    raise ValueError(f"Unsupported architecture: {arch}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DenseNet-121 or Swin-T on CXR manifests.")
    parser.add_argument("--model", choices=["densenet121", "swin_t"], required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, default="Custom-CXR-Dataset")
    parser.add_argument("--version", type=str, default="1.0.0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--imagenet-init", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    train_ds = CXRManifestDataset(args.train_csv, build_training_transform())
    labels = train_ds.labels
    val_ds = CXRManifestDataset(args.val_csv, build_inference_transform(), labels=labels)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args.model, args.imagenet_init, num_classes=len(labels)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = None
    best_val_probs = None
    best_val_targets = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * images.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        probs_list, targets_list = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                loss = criterion(logits, targets)
                val_loss += float(loss.item()) * images.size(0)
                probs_list.append(torch.sigmoid(logits).cpu().numpy())
                targets_list.append(targets.cpu().numpy())
        val_loss /= len(val_ds)
        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_val_probs = np.vstack(probs_list)
            best_val_targets = np.vstack(targets_list)

    if best_state is None or best_val_probs is None or best_val_targets is None:
        raise RuntimeError("Training completed without producing a valid checkpoint.")

    tuned_thresholds = tune_thresholds_on_validation(best_val_targets, best_val_probs, labels)
    val_summary = evaluate_multilabel_predictions(
        best_val_targets, best_val_probs, thresholds=tuned_thresholds, labels=labels
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "architecture": args.model,
        "model_version": f"{args.model}-cxr-v{args.version}",
        "trained_for_cxr": True,
        "pretrained_imagenet_only": False,
        "training_dataset": args.dataset_name,
        "labels": labels,
        "thresholds": tuned_thresholds,
        "validation_metrics": val_summary["macro_averages"],
        "state_dict": best_state,
    }
    torch.save(checkpoint_payload, args.output)
    print(f"Saved trained checkpoint to {args.output}")


if __name__ == "__main__":
    main()
