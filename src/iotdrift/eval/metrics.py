"""Evaluation metrics for the device-identification baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, recall_score


def evaluate(
    y_true: Any,
    y_pred: Any,
    proba: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    """Return scalar and per-class metrics for one test set.

    ``proba`` must be a 2-d array whose columns follow the same order as
    ``classes``.  Macro metrics are computed over the label-set classes that
    are actually present in ``y_true``; the absent classes are reported
    separately so a small test day is not mistaken for a failed class.
    """
    present = sorted(set(y_true) & set(classes))
    absent = [cls for cls in classes if cls not in set(y_true)]

    macro_f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    recalls = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    per_class_recall = dict(zip(present, recalls, strict=True))

    auprc_values = []
    for cls in present:
        column = classes.index(cls)
        y_binary = (np.asarray(y_true) == cls).astype(int)
        auprc_values.append(float(average_precision_score(y_binary, proba[:, column])))
    macro_auprc = float(np.mean(auprc_values)) if auprc_values else 0.0

    return {
        "macro_f1": macro_f1,
        "macro_auprc": macro_auprc,
        "per_class_recall": per_class_recall,
        "absent_classes": absent,
        "n_test": int(len(y_true)),
    }


def aggregate(metric_dicts: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Aggregate scalar metrics into ``{metric: (mean, std)}`` tuples.

    ``std`` uses ``ddof=1`` (sample standard deviation) when there is more than
    one seed, and ``ddof=0`` for a single value so the result is 0 rather than
    NaN.
    """
    keys: list[str] = []
    for metrics in metric_dicts:
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and key not in keys:
                keys.append(key)

    ddof = 1 if len(metric_dicts) > 1 else 0
    result: dict[str, tuple[float, float]] = {}
    for key in keys:
        values = [
            float(metrics[key])
            for metrics in metric_dicts
            if key in metrics and isinstance(metrics[key], (int, float))
        ]
        result[key] = (float(np.mean(values)), float(np.std(values, ddof=ddof)))
    return result
