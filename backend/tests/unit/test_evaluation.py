"""Unit tests for multi-label evaluation metrics and validation threshold tuning."""

from __future__ import annotations

import numpy as np
from app.ml.evaluation import evaluate_multilabel_predictions, tune_thresholds_on_validation


def test_evaluation_metrics_and_validation_threshold_tuning() -> None:
    labels = ["LabelA", "LabelB"]
    y_true_val = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [0, 0]])
    y_prob_val = np.array(
        [
            [0.85, 0.15],
            [0.72, 0.25],
            [0.20, 0.88],
            [0.30, 0.76],
            [0.90, 0.65],
            [0.10, 0.20],
        ]
    )

    tuned = tune_thresholds_on_validation(y_true_val, y_prob_val, labels=labels)
    assert set(tuned.keys()) == {"LabelA", "LabelB"}
    assert 0.1 <= tuned["LabelA"] <= 0.9

    y_true_test = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    y_prob_test = np.array([[0.92, 0.12], [0.18, 0.89], [0.81, 0.77], [0.08, 0.14]])
    metrics = evaluate_multilabel_predictions(
        y_true_test,
        y_prob_test,
        thresholds=tuned,
        labels=labels,
        inference_times_ms=[12.5, 14.0, 11.5, 13.0],
    )

    assert metrics["num_samples"] == 4
    assert metrics["macro_averages"]["auroc"] == 1.0
    assert metrics["macro_averages"]["precision"] == 1.0
    assert metrics["macro_averages"]["recall_sensitivity"] == 1.0
    assert metrics["macro_averages"]["specificity"] == 1.0
    assert metrics["macro_averages"]["f1_score"] == 1.0
    assert metrics["inference_latency"]["samples"] == 4
    assert len(metrics["per_class"]) == 2
    assert metrics["per_class"][0]["roc_curve"] is not None
    assert metrics["per_class"][0]["pr_curve"] is not None
