"""Evaluation CLI for trained DenseNet-121 and Swin-T Chest X-ray checkpoints.

Thresholds are tuned strictly on `--val-csv` (when supplied) and evaluated once on `--test-csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.constants import CXR_LABELS
from app.ml.evaluation import evaluate_multilabel_predictions, tune_thresholds_on_validation
from app.ml.models import DenseNet121CXR, SwinTransformerCXR
from app.ml.preprocessing import build_inference_transform

from ml.train import CXRManifestDataset


def _predict_dataset(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    probs_all, targets_all, latencies = [], [], []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            t0 = time.perf_counter()
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / max(1, images.size(0))
            latencies.extend([per_item_ms] * images.size(0))
            probs_all.append(probs)
            targets_all.append(targets.numpy())
    return np.vstack(targets_all), np.vstack(probs_all), latencies


def _save_curves(metrics: dict, output_dir: Path) -> None:
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    for row in metrics["per_class"]:
        if row["roc_curve"]:
            ax_roc.plot(
                row["roc_curve"]["fpr"],
                row["roc_curve"]["tpr"],
                label=f"{row['disease_label']} (AUC={row['auroc']:.3f})",
            )
        if row["pr_curve"]:
            ax_pr.plot(
                row["pr_curve"]["recall"],
                row["pr_curve"]["precision"],
                label=f"{row['disease_label']} (AP={row['average_precision']:.3f})",
            )
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("Multi-label ROC Curves")
    ax_roc.legend(fontsize=7, loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig_roc)

    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Multi-label Precision-Recall Curves")
    ax_pr.legend(fontsize=7, loc="lower left")
    fig_pr.tight_layout()
    fig_pr.savefig(output_dir / "pr_curves.png", dpi=150)
    plt.close(fig_pr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained CXR model on untouched test set.")
    parser.add_argument("--model", choices=["densenet121", "swin_t"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if payload.get("trained_for_cxr") is not True:
        raise ValueError("Checkpoint must have trained_for_cxr=True before evaluation.")

    labels = list(payload.get("labels") or CXR_LABELS)
    model = (
        DenseNet121CXR(num_classes=len(labels))
        if args.model == "densenet121"
        else SwinTransformerCXR(num_classes=len(labels))
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)

    thresholds = payload.get("thresholds") or {label: 0.5 for label in labels}
    if args.val_csv is not None:
        val_ds = CXRManifestDataset(args.val_csv, build_inference_transform(), labels=labels)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        val_true, val_prob, _ = _predict_dataset(model, val_loader, device)
        thresholds = tune_thresholds_on_validation(val_true, val_prob, labels=labels)

    test_ds = CXRManifestDataset(args.test_csv, build_inference_transform(), labels=labels)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    y_true, y_prob, latencies = _predict_dataset(model, test_loader, device)

    results = evaluate_multilabel_predictions(
        y_true, y_prob, thresholds=thresholds, labels=labels, inference_times_ms=latencies
    )
    results["model_version"] = payload.get("model_version")
    results["architecture"] = args.model

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    _save_curves(results, args.output_dir)
    print(json.dumps(results["macro_averages"], indent=2))


if __name__ == "__main__":
    main()
