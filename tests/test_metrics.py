"""Tests for baseline evaluation metrics."""

from __future__ import annotations

import numpy as np

from iotdrift.eval.metrics import aggregate, evaluate


def test_perfect_predictions_score_one() -> None:
    classes = ["a", "b", "c"]
    y_true = np.array(["a", "a", "b", "b", "c", "c"])
    y_pred = y_true.copy()
    proba = np.zeros((len(y_true), len(classes)))
    for i, cls in enumerate(classes):
        proba[y_true == cls, i] = 1.0

    metrics = evaluate(y_true, y_pred, proba, classes)

    assert metrics["macro_f1"] == 1.0
    assert metrics["macro_auprc"] == 1.0
    assert metrics["per_class_recall"] == {"a": 1.0, "b": 1.0, "c": 1.0}
    assert metrics["absent_classes"] == []


def test_absent_class_is_reported() -> None:
    classes = ["a", "b", "c"]
    y_true = np.array(["a", "a", "b", "b"])
    y_pred = y_true.copy()
    proba = np.zeros((len(y_true), len(classes)))
    proba[0:2, 0] = 1.0
    proba[2:4, 1] = 1.0

    metrics = evaluate(y_true, y_pred, proba, classes)

    assert metrics["absent_classes"] == ["c"]
    assert set(metrics["per_class_recall"]) == {"a", "b"}
    assert metrics["macro_f1"] == 1.0
    assert metrics["macro_auprc"] == 1.0


def test_aggregate_single_seed_std_is_zero() -> None:
    aggregated = aggregate([{"macro_f1": 0.8, "n_test": 10}])
    assert aggregated["macro_f1"] == (0.8, 0.0)
    assert aggregated["n_test"] == (10.0, 0.0)


def test_aggregate_many_seeds_uses_sample_std() -> None:
    aggregated = aggregate([{"macro_f1": 0.6}, {"macro_f1": 0.8}])
    mean, std = aggregated["macro_f1"]
    assert mean == 0.7
    assert std == np.std([0.6, 0.8], ddof=1)
