"""Multi-label evaluation metrics, threshold tuning on validation data, and latency measurement."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from app.ml.constants import CXR_LABELS


@dataclass
class ClassEvaluationMetrics:
    disease_label: str
    threshold: float
    auroc: float | None
    average_precision: float | None
    precision: float
    recall_sensitivity: float
    specificity: float
    f1_score: float
    tp: int
    fp: int
    tn: int
    fn: int
    support_positive: int
    support_negative: int
    roc_curve: dict[str, list[float]] | None
    pr_curve: dict[str, list[float]] | None


def tune_thresholds_on_validation(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    labels: list[str] = CXR_LABELS,
) -> dict[str, float]:
    """Tune per-class probability thresholds strictly on validation predictions.

    Selects the threshold in `[0.10, 0.90]` maximizing F1 score on validation data.
    Never uses test data.
    """
    if y_true_val.shape != y_prob_val.shape:
        raise ValueError("y_true_val and y_prob_val must have identical shape.")
    if y_true_val.shape[1] != len(labels):
        raise ValueError("Column count must match number of labels.")

    tuned: dict[str, float] = {}
    candidates = np.linspace(0.10, 0.90, 81)
    for idx, label in enumerate(labels):
        yt = y_true_val[:, idx]
        yp = y_prob_val[:, idx]
        if len(np.unique(yt)) < 2:
            tuned[label] = 0.5
            continue
        best_thr = 0.5
        best_f1 = -1.0
        for thr in candidates:
            preds = (yp >= thr).astype(int)
            score = float(f1_score(yt, preds, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_thr = float(round(float(thr), 4))
        tuned[label] = best_thr
    return tuned


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float] | None = None,
    labels: list[str] = CXR_LABELS,
    inference_times_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive multi-label clinical evaluation metrics from real model outputs."""
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have identical shape.")
    if y_true.shape[1] != len(labels):
        raise ValueError("Column count must match labels.")

    thr_map = thresholds or {label: 0.5 for label in labels}
    y_pred = np.zeros_like(y_true, dtype=int)
    per_class: list[dict[str, Any]] = []
    aurocs: list[float] = []

    for idx, label in enumerate(labels):
        thr = float(thr_map.get(label, 0.5))
        yt = y_true[:, idx].astype(int)
        yp = y_prob[:, idx].astype(float)
        pred_col = (yp >= thr).astype(int)
        y_pred[:, idx] = pred_col

        tn, fp, fn, tp = confusion_matrix(yt, pred_col, labels=[0, 1]).ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        prec = float(precision_score(yt, pred_col, zero_division=0))
        rec = float(recall_score(yt, pred_col, zero_division=0))
        f1 = float(f1_score(yt, pred_col, zero_division=0))

        auroc: float | None = None
        ap: float | None = None
        roc_data: dict[str, list[float]] | None = None
        pr_data: dict[str, list[float]] | None = None

        if len(np.unique(yt)) == 2:
            auroc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aurocs.append(auroc)
            fpr, tpr, roc_thrs = roc_curve(yt, yp)
            p_curve, r_curve, pr_thrs = precision_recall_curve(yt, yp)
            roc_data = {
                "fpr": [float(x) for x in fpr],
                "tpr": [float(x) for x in tpr],
                "thresholds": [float(x) for x in roc_thrs],
            }
            pr_data = {
                "precision": [float(x) for x in p_curve],
                "recall": [float(x) for x in r_curve],
                "thresholds": [float(x) for x in pr_thrs],
            }

        per_class.append(
            {
                "disease_label": label,
                "threshold": thr,
                "auroc": auroc,
                "average_precision": ap,
                "precision": prec,
                "recall_sensitivity": rec,
                "specificity": specificity,
                "f1_score": f1,
                "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
                "support_positive": int((yt == 1).sum()),
                "support_negative": int((yt == 0).sum()),
                "roc_curve": roc_data,
                "pr_curve": pr_data,
            }
        )

    macro_auroc = float(np.mean(aurocs)) if aurocs else None
    micro_auroc: float | None = None
    if len(np.unique(y_true.ravel())) == 2:
        micro_auroc = float(roc_auc_score(y_true.ravel(), y_prob.ravel()))

    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    micro_precision = float(precision_score(y_true, y_pred, average="micro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    micro_recall = float(recall_score(y_true, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_specificity = float(np.mean([row["specificity"] for row in per_class]))

    latency_summary = None
    if inference_times_ms:
        arr = np.asarray(inference_times_ms, dtype=float)
        latency_summary = {
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "samples": int(len(arr)),
        }

    return {
        "num_samples": int(y_true.shape[0]),
        "num_classes": len(labels),
        "macro_averages": {
            "auroc": macro_auroc,
            "precision": macro_precision,
            "recall_sensitivity": macro_recall,
            "specificity": macro_specificity,
            "f1_score": macro_f1,
        },
        "micro_averages": {
            "auroc": micro_auroc,
            "precision": micro_precision,
            "recall_sensitivity": micro_recall,
            "f1_score": micro_f1,
        },
        "inference_latency": latency_summary,
        "per_class": per_class,
    }


def measure_inference_latency_ms(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
) -> tuple[np.ndarray, float]:
    """Run forward inference with `torch.no_grad()` and measure wall-clock latency in ms."""
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return probs, elapsed_ms
